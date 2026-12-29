// Rebind a Qwen execution graph at a committed boundary, without a file reader or a warm-up pass.
#include "models/shared/qwen-family/migration.h"

#include <algorithm>
#include <cstring>
#include "models/shared/qwen-family/fixed_state.h"
#include "models/shared/qwen-family/expert_reshard.h"

namespace engine::qwen_family {

Runtime::Runtime(Runtime &source, Migration &move)
    : opt_(move.options(source.opt_)), files_(source.files_), gguf_(*files_) {}

void Runtime::initialize(Runtime &source, Migration &move, const Binding &binding) {
  source.wait_commit();
  source.join_round();
  source.settle_moves();
  source.finish_remap();
  source.discard_round();
  Transition tx{source, *this, move};
  try {
    initialize("resident", binding, &tx);
    tx.state();
  } catch (...) {
    move.drain.reverse();
    throw;
  }
}

void Runtime::Transition::track() {
  auto &d = move.drain;
  if (source.share_) move.require_backing(source.vm_remap_.kv_mapped());
  size_t scratch_bytes = 0;
  for (uint32_t l = 0; l < source.shape_.layers; ++l) {
    const auto &h = *source.host_layers_[l];
    // One expert in quant runs and at most two full down matrices in file order.
    scratch_bytes = std::max<size_t>(scratch_bytes, 2 * h.gate_bytes + 3 * h.down_bytes + 3 * 256);
    for (auto *p : h.arena)
      if (p) d.remember(l, p, 2 * h.gate_bytes + h.down_bytes);
  }
  d.host(scratch_bytes);
  if (source.opt_.profile_routing) counts = source.routing_counts();
  for (auto &card : source.cards_) {
    const auto i = card->dev;
    for (auto &block : card->spare) d.spare(*source.rt_, i, block, source.blk_);
    d.source(*source.rt_, i, *card->up, source.card_vram_[i]);
    scratch(*card);
    for (auto &r : card->kv) d.range(*source.rt_, i, *card->up, r, source.blk_);
    for (uint32_t l = card->l0; l < card->l1 && l < card->cache.size(); ++l)
      d.range(*source.rt_, i, *card->up, card->cache[l], source.blk_, l);
  }
  for (uint32_t i = 0; i < target.ncards_; ++i)
    d.track(*target.rt_, i, target.card_vram_[i], target.opt_.reserve_bytes);
}

double Runtime::Transition::copy_rate(uint32_t dev) const {
  const auto &pci = target.rt_->cards()[dev].pci;
  for (uint32_t i = 0; i < source.ncards_; ++i)
    if (source.rt_->cards()[i].pci == pci) return source.info_.copy_bytes_per_s[i];
  return source.info_.copy_bytes_per_s[0];
}

void Runtime::Transition::embedding() {
  // A file mapping (demand-paged by the ordinary token lookup) or a full copy in KV slab padding.
  auto &t = target.token_embedding_ = source.token_embedding_;
  target.embedding_storage_ = source.embedding_storage_;
  if (t.data == target.gguf_.tensor("token_embd.weight").data || target.embedding_storage_) return;
  auto *dst = target.host_pool_->claim_padding(HostPoolTag::kv, t.bytes);
  if (!dst) {
    move.drain.host(t.bytes);
    target.embedding_storage_ = std::make_shared_for_overwrite<uint8_t[]>(t.bytes);
    dst = target.embedding_storage_.get();
  }
  std::memcpy(dst, t.data, t.bytes);
  t.data = dst;
}

void Runtime::Transition::layer(Card &card, uint32_t l) {
  const auto &s = target.shape_;
  const uint32_t g = source.layer_group_[l];
  auto &from = source.home(l);
  auto &a = from.layers[l], &b = card.layers[l];
  auto clone = [&](auto &dst, auto *src) { replicate(card, dst, from, src); };
  for (uint32_t i : {0, 1}) {
    clone(b.hc_norm[i], a.hc_norm[i]);
    clone(b.hc_down[i], a.hc_down[i]);
    clone(b.hc_up[i], a.hc_up[i]);
  }
  auto project = [&](Mat Layer::*field, uint32_t offset, uint32_t count, bool cols = false, uint32_t runs = 1) {
    b.*field = matrix(card, g, [&](const Card &r) { return r.layers[l].*field; }, offset, count, cols, runs);
  };
  if (a.attn) {
    const uint32_t q = card.nq * s.att_key, k = card.nkv * s.att_key;
    project(&Layer::q, 2 * card.c * q, 2 * q);
    project(&Layer::k, card.c * k, k);
    project(&Layer::v, card.c * k, k);
    project(&Layer::o, card.c * q, q, true);
    clone(b.qn, a.qn);
    clone(b.kn, a.kn);
    clone(b.iqn, a.iqn);
    clone(b.ikn, a.ikn);
    clone(b.idx_w, a.idx_w);
  } else {
    // The Q and K bands and every V band have the same key cut. The paired Z and output
    // tensors use just the V bands, the latter sharded along the inner dimension.
    const uint32_t start = card.kh0 * s.gdn_d, n = card.nkh * s.gdn_d, v = s.gdn_vh / s.gdn_kh;
    project(&Layer::qkv, start, n, false, 2 + v);
    project(&Layer::z, start, n, false, v);
    project(&Layer::out, start, n, true, v);
    auto band = [&]<typename T>(T *Layer::*field, size_t unit, uint32_t runs) {
      unit *= sizeof(T);
      std::vector<shared::Stripe> parts;
      for (uint32_t r = 0; r < from.C; ++r) {
        auto &p = source.group_card(g, r);
        parts.push_back({{p.up.get(), p.layers[l].*field}, unit * p.nkh});
      }
      b.*field = target.upload<T>(card, nullptr, unit * card.nkh * runs);
      transfer.stripes({card.up.get(), b.*field}, parts, card.kh0 * unit, card.nkh * unit, runs);
    };
    band(&Layer::ab, s.embd, 2 * v);
    band(&Layer::conv, s.gdn_d * s.gdn_conv, 2 + v);
    band(&Layer::A, 1, v);
    band(&Layer::dt, 1, v);
    clone(b.ssm_norm, a.ssm_norm);
  }
  clone(b.router, a.router);
  project(&Layer::sh_gate, card.ff0, card.ff);
  project(&Layer::sh_up, card.ff0, card.ff);
  project(&Layer::sh_down, card.ff0, card.ff, true);
}

void Runtime::Transition::output(Card &card) {
  if (card.last()) {
    const uint32_t g = source.ngroups() - 1;
    auto &from = source.group_card(g, 0);
    replicate(card, card.out_norm, from, from.out_norm);
    replicate(card, card.out_down, from, from.out_down);
    replicate(card, card.out_up, from, from.out_up);
    card.head = matrix(card, g, [](const Card &r) { return r.head; }, card.vocab0, card.vocab_n);
  }
  if (card.holds(1)) {
    auto &from = source.home(1);
    replicate(card, card.ple_k, from, from.ple_k);
    replicate(card, card.ple_v, from, from.ple_v);
    replicate(card, card.ple_gk, from, from.ple_gk);
    replicate(card, card.ple_gq, from, from.ple_gq);
    replicate(card, card.ple_gc, from, from.ple_gc);
    replicate(card, card.ple_conv, from, from.ple_conv);
  }
}

void Runtime::Transition::fixed(uint32_t slot, const uint8_t *src, uint8_t *dst) {
  // A checkpoint concatenates the regions in physical-device order; the live version
  // has the very same logical stripes, but in separate allocations on the owners.
  std::map<const void *, const uint8_t *> packed;
  auto index = [&](Runtime &model, const uint8_t *bytes) {
    if (!bytes) return;
    for (auto &card : model.cards_)
      for_regions(*card, slot, [&](uint8_t *p, size_t n) {
        packed.emplace(p, bytes);
        bytes += n;
      });
  };
  index(source, src);
  index(target, dst);
  auto region = [&](Card &c, const void *p) {
    return src ? shared::Region{nullptr, packed.at(p)} : shared::Region{c.up.get(), p};
  };
  const auto &s = source.shape_;
  const uint32_t v = s.gdn_vh / s.gdn_kh;
  for (auto &c : target.cards_) {
    for (uint32_t l = c->l0; l < c->l1; ++l) {
      auto &b = c->layers[l];
      if (b.attn) continue;
      const uint32_t g = source.layer_group_[l];
      auto part = [&](auto locate, size_t unit, uint32_t rows) {
        std::vector<shared::Stripe> parts;
        for (uint32_t r = 0; r < source.group_width(g); ++r) {
          Card &a = source.group_card(g, r);
          parts.push_back({region(a, locate(a.layers[l])), a.nkh * unit});
        }
        transfer.stripes(region(*c, locate(b)), parts, c->kh0 * unit, c->nkh * unit, rows);
      };
      part([&](Layer &a) { return a.conv_state + slot * a.conv_stride; }, s.gdn_d * 4, (s.gdn_conv - 1) * (2 + v));
      part([&](Layer &a) { return a.S + slot * a.S_stride; }, s.gdn_d * s.gdn_d * 4, v);
    }
    if (c->holds(1)) {
      auto &a = source.home(1);
      transfer.copy(region(*c, c->ple_hist + slot * c->ple_stride), region(a, a.ple_hist + slot * a.ple_stride),
                    c->ple_stride * 4);
    }
  }
}

void Runtime::Transition::pages() {
  const auto map = std::span(move.target.page_map, move.target.old_pages);
  const auto runs = shared::page_runs(map);
  const auto &s = target.shape_;
  for (auto &c : target.cards_) {
    for (uint32_t l = c->l0; l < c->l1; ++l) {
      auto &b = c->layers[l];
      if (!b.attn) continue;
      const uint32_t g = source.layer_group_[l], width = source.group_width(g);
      // The streamed layout writes through at the end of every submitted pass. Only the
      // canonical host copy moves; the destination starts with an empty, unclaimed ring.
      for (const auto &run : runs) {
        for (bool key : {true, false}) {
          auto cells = [&](Runtime &model, Card &a, uint32_t page) -> shared::Stripe {
            auto &layer = a.layers[l];
            const size_t stride = size_t(a.nkv) * s.kv_head_bytes();
            const shared::Region buffer = model.kv_res_
                ? shared::Region{nullptr, key ? layer.khost : layer.vhost}
                : shared::Region{a.up.get(), key ? layer.kc : layer.vc};
            return {buffer.at(page * stride * KV_PAGE_CELLS), stride};
          };
          std::vector<shared::Stripe> parts;
          for (uint32_t r = 0; r < width; ++r)
            parts.push_back(cells(source, source.group_card(g, r), run.from));
          const auto to = cells(target, *c, run.to);
          transfer.stripes(to.region, parts, c->c * to.width, to.width, size_t(run.count) * KV_PAGE_CELLS);
        }
      }
      // Raw and pooled keys have a single owner, chosen by physical page number, not by KV head.
      for (uint32_t r = 0; r < width; ++r) {
        Card &a = source.group_card(g, r);
        for (auto run : shared::page_runs(map, width, c->C, r, c->c)) {
          auto copy = [&](const void *to, const void *from, size_t bytes) {
            transfer.copy(shared::Region{c->up.get(), to}.at(run.to * bytes),
                          shared::Region{a.up.get(), from}.at(run.from * bytes), run.count * bytes);
          };
          copy(b.raw, a.layers[l].raw, KV_PAGE_CELLS * s.idx_key_bytes());
          copy(b.pooled, a.layers[l].pooled, s.idx_d * 4);
        }
      }
    }
  }
  for (uint32_t i = 0; i < move.tables.size(); ++i)
    target.set_pages(i, 0, move.tables[i].data(), move.tables[i].size());
}

void Runtime::Transition::state() {
  pages();
  for (uint32_t i = 0; i < move.positions.size(); ++i)
    if (move.positions[i] != UINT32_MAX) fixed(i);
  if (!move.checkpoints.empty()) {
    target.alloc_checkpoints(move.checkpoints.size(), target.slot_state_bytes(), move.converted);
    for (uint32_t i = 0; i < move.checkpoints.size(); ++i)
      if (move.checkpoints[i]) fixed(0, move.checkpoints[i], move.converted[i]);
  }
  target.images_ = source.images_;
  target.blocks_ = source.blocks_;
  std::copy_n(source.rope_, target.opt_.slots, target.rope_);
  target.use_ = source.use_;
  if (target.opt_.profile_routing) {
    for (auto &card : target.cards_) {
      if (!card->pc || !card->pc->prof) continue;
      card->up->copy(card->pc->prof, counts.data(), counts.size() * sizeof(uint32_t));
      card->up->synchronize();
    }
  }
  if (target.drafter_) target.drafter_->inherit(*source.drafter_);
  target.dffirst_ = source.dffirst_;
}

void Runtime::Transition::mtp(Card &card) {
  const auto &s = *target.mtp_shape_;
  const auto &old = source.mtp_split_, &split = target.mtp_split_;
  const uint32_t g = source.ngroups() - 1;
  auto &from = source.group_card(g, 0);
  auto &a = *from.mtp, &b = *card.mtp;
  auto clone = [&](auto &dst, auto *src) { replicate(card, dst, from, src); };
  clone(b.ge, a.ge);
  clone(b.gh, a.gh);
  clone(b.fc_e, a.fc_e);
  clone(b.fc_h, a.fc_h);
  for (uint32_t i : {0, 1}) {
    clone(b.hc_norm[i], a.hc_norm[i]);
    clone(b.hc_down[i], a.hc_down[i]);
    clone(b.hc_up[i], a.hc_up[i]);
  }
  clone(b.qn, a.qn);
  clone(b.kn, a.kn);
  clone(b.router, a.router);
  clone(b.mx_norm, a.mx_norm);
  clone(b.mx_down, a.mx_down);
  clone(b.mx_up, a.mx_up);
  clone(b.slot_map, a.slot_map);
  clone(b.first, a.first);
  b.first_host = a.first_host;

  auto shard = [&]<typename T>(T *MtpCard::*field, size_t bytes, size_t rows = 1) {
    std::vector<shared::Stripe> stripes;
    for (uint32_t r = 0; r < from.C; ++r) {
      auto &p = source.group_card(g, r);
      stripes.push_back({{p.up.get(), (*p.mtp).*field}, bytes / from.C});
    }
    const size_t width = bytes / card.C;
    b.*field = target.upload<T>(card, nullptr, width * rows);
    transfer.stripes({card.up.get(), b.*field}, stripes, card.c * width, width, rows);
  };
  const uint32_t E = s.target.embd;
  shard(&MtpCard::q, 4ull * E * s.heads * s.head_dim);
  shard(&MtpCard::k, 2ull * E * s.kv_heads * s.head_dim);
  shard(&MtpCard::v, 2ull * E * s.kv_heads * s.head_dim);
  shard(&MtpCard::o, 2ull * s.heads * s.head_dim, E);
  shard(&MtpCard::sh_gate, 2ull * E * s.ff);
  shard(&MtpCard::sh_up, 2ull * E * s.ff);
  shard(&MtpCard::sh_down, 2ull * s.ff, E);
  b.kv_stride = target.opt_.max_ctx * split.kv_cell_bytes;
  const size_t rows = size_t(target.opt_.slots) * target.opt_.max_ctx;
  shard(&MtpCard::kc, card.C * split.kv_cell_bytes, rows);
  shard(&MtpCard::vc, card.C * split.kv_cell_bytes, rows);

  // The draft can have its own widths and types, including a quantized copy of a raw companion.
  // Reuse those exact blocks; never ask the raw loader to quantize them again.
  b.cache = target.upload<uint8_t>(card, nullptr, s.experts * split.slot_bytes);
  for (uint32_t e = 0; e < s.experts; ++e) {
    auto field = [&](uint64_t prev, uint64_t next, bool down) {
      std::vector<shared::MatrixShard> parts;
      for (uint32_t r = 0; r < from.C; ++r) {
        auto &p = source.group_card(g, r);
        parts.push_back({{p.up.get(), p.mtp->cache + e * old.slot_bytes + prev}, down ? E : old.ff,
                         down ? old.ff : E, WeightLayout::quant_runs});
      }
      const shared::MatrixShard dest{{card.up.get(), b.cache + e * split.slot_bytes + next},
                                     down ? E : split.ff, down ? split.ff : E, WeightLayout::quant_runs};
      transfer.matrix(down ? s.down_type : s.gu_type, dest, parts, card.c * split.ff, down);
    };
    field(0, 0, false);
    field(old.up_off, split.up_off, false);
    field(old.down_off, split.down_off, true);
  }
}

void Runtime::Transition::arena(std::span<const uint32_t> cached) {
  if (!target.opt_.anon_arena) return;
  std::vector<uint8_t> reserved;
  for (const auto &p : source.anon_pieces_) reserved.push_back(p.reserved);
  uint32_t pieces = 0;
  uint64_t left = 0;
  for (uint32_t l = 0; l < cached.size(); ++l) {
    const auto &h = *target.host_layers_[l];
    const auto cap = target.cold_ ? target.opt_.host_experts[l] : h.bank.experts;
    const auto n = std::min(cap, h.bank.experts - (target.share_ ? target.cache_slots(l, 0) : cached[l]));
    const auto bytes = shared::align256(2 * h.gate_bytes + h.down_bytes);
    for (uint32_t i = 0; i < n; ++i) {
      if (left < bytes) {
        ++pieces;
        left = kArenaPiece;
      }
      left -= bytes;
    }
  }
  reuse = shared::recycle(reserved, pieces, target.opt_.hugetlb_arena ? target.opt_.arena_huge_pieces : 0);
}

uint8_t *Runtime::Transition::piece(uint64_t bytes) {
  if (target.opt_.anon_arena && target.arena_left_ < bytes) {
    const auto j = target.anon_pieces_.size();
    const auto i = reuse.pieces.at(j);
    if (i == shared::Recycle::fresh) {
      const bool huge = reuse.extra_huge != 0;
      if (huge) --reuse.extra_huge;
      return target.arena_piece(bytes, huge);
    }
    const auto &p = source.anon_pieces_.at(i);
    target.anon_pieces_.push_back({Mapping(nullptr, Unmap{0}), p.at, 0, p.in_huge, p.reserved});
    if (p.reserved) {
      move.drain.adopt(target.host_pool_->borrow_piece(*source.host_pool_, p.at));
    } else {
      move.drain.adopt([&a = source, &b = target, i, j] {
        b.anon_pieces_[j].map = std::move(a.anon_pieces_[i].map);
      });
    }
    target.arena_at_ = p.at;
    target.arena_left_ = kArenaPiece;
  }
  return target.arena_piece(bytes);
}

void Runtime::Transition::bank(Runtime &from, Runtime &to, uint32_t l, bool reverse) {
  auto &a = *from.host_layers_[l], &b = *to.host_layers_[l];
  auto slots = [&](Runtime &rt, int32_t index, bool undo) {
    std::vector<shared::Region> parts;
    if (index < 0) return parts;
    const uint32_t g = rt.layer_group_[l];
    for (uint32_t r = 0; r < rt.group_width(g); ++r) {
      Card &c = rt.group_card(g, r);
      Layer &x = c.layers[l];
      const shared::Region base{c.up.get(), x.cache + index * x.slot_bytes};
      parts.push_back(undo ? move.drain.restore_to(base) : base);
    }
    return parts;
  };
  for (uint32_t e = 0; e < b.bank.experts; ++e) {
    auto &d = move.drain;
    if (b.tier(e) == shared::ExpertTier::disk) {
      if (!reverse && a.arena[e]) d.preserve(a.arena[e]);
      continue;
    }
    auto *dst = b.arena[e];
    if (dst) {
      // An unchanged arena slot changes ownership at commit without a copy or undo image.
      if (!reverse && dst == a.arena[e] && a.down_parts == b.down_parts && a.slices[0].rows == b.slices[0].rows)
        continue;
      if (!reverse) d.protect(l, dst, 2 * b.gate_bytes + b.down_bytes);
      else if (!(dst = d.recover(dst))) continue;
    }
    auto in = slots(from, a.slot_of[e], false), out = slots(to, b.slot_of[e], reverse);
    ExpertLeases lease(from.cold_.get());
    ExpertWeights host{};
    if (in.empty()) {
      if (a.arena[e]) host = a.view(reverse ? a.arena[e] : d.read(a.arena[e]));
      else {
        if (reverse) throw std::logic_error("a disk slot cannot be an undo record");
        host = lease.get(a, e);
      }
    }
    reshard_expert(transfer, {a, in, host}, b, out, dst);
  }
}

void Runtime::Transition::experts() {
  auto &rt = *target.rt_;
  for (uint32_t l = 0; l < target.shape_.layers; ++l) {
    const uint32_t g = target.layer_group_[l];
    for (uint32_t r = 0; r < target.group_width(g); ++r) {
      Card &c = target.group_card(g, r);
      if (c.cache.empty()) continue;
      auto &region = c.cache[l];
      if (region.fixed) rt.vm_map(region.va, region.fixed, rt.vm_create(c.dev, region.fixed));
      const size_t n = extra.empty() ? 0 : extra[l];
      for (size_t i = 0; i < n; ++i) {
        const auto block = rt.vm_create(c.dev, target.blk_);
        rt.vm_map(region.va + region.fixed + i * target.blk_, target.blk_, block);
        region.blocks.push_back(block);
      }
      move.drain.replacement(l, rt, c.dev, region, target.blk_);
    }
    bank(source, target, l, false);
    bool reversible = true;
    const HostLayer &old = *source.host_layers_[l];
    for (uint32_t e = 0; e < old.bank.experts; ++e)
      if (old.slot_of[e] >= 0 && target.host_layers_[l]->tier(e) == shared::ExpertTier::disk)
        reversible = false;
    std::function<void()> undo;
    if (reversible) undo = [this, l] { bank(target, source, l, true); };
    move.drain.moved(l, std::move(undo), [this, g, l] {
      for (uint32_t r = 0; r < target.group_width(g); ++r) {
        Card &c = target.group_card(g, r);
        if (!c.cache.empty()) shared::Drain::drop(*target.rt_, c.cache[l], target.blk_);
      }
    });
  }
  for (uint32_t d = 0; d < spare.size(); ++d)
    for (size_t i = 0; i < spare[d]; ++i)
      target.cards_[d]->spare.push_back(rt.vm_create(d, target.blk_));
}

// The two CPU-mapped prompt buffers are ordinary device allocations, not VM. They have no
// live contents between passes. Only rebuild their views and prompt lists on rollback.
void Runtime::Transition::scratch(Card &card) {
  if (!card.pc) return;
  auto &p = *card.pc;
  auto &m = source;
  if (!p.stage && !p.reg0_cpu) return;
  const auto stage = reinterpret_cast<uintptr_t>(p.stage);
  const auto reg = reinterpret_cast<uintptr_t>(p.reg[0]);
  const size_t bytes = p.stage ? m.rt_->allocation_size(p.stage) : 0;
  const bool mapped = p.reg0_cpu != nullptr, copies = bool(p.copy);
  std::vector<uint32_t> keys;
  for (const auto &[key, list] : p.lists) keys.push_back(key);
  move.drain.scratch(*m.rt_, card.dev, [&m, &p] {
    p.lists.clear();
    p.copy.reset();
    for (auto &[key, ts] : p.trace) m.rt_->free(ts);
    p.trace.clear();
    if (p.stage) m.rt_->free(std::exchange(p.stage, nullptr));
    if (p.reg0_cpu) m.rt_->free(std::exchange(p.reg[0], nullptr));
  }, [&m, &card, &p, keys = std::move(keys), reg, stage, bytes, mapped, copies] {
    if (bytes && !p.stage)
      p.stage = static_cast<uint8_t *>(m.rt_->alloc_device_mapped(card.dev, bytes, p.stage_cpu));
    if (mapped && !p.reg[0])
      p.reg[0] = static_cast<uint8_t *>(m.rt_->alloc_device_mapped(card.dev, p.reg_bytes[0], p.reg0_cpu));
    auto rebase = [&]<typename T>(T *&ptr) {
      const auto pos = reinterpret_cast<uintptr_t>(ptr);
      if (pos >= stage && pos - stage < bytes) ptr = reinterpret_cast<T *>(p.stage + (pos - stage));
      else if (mapped && pos >= reg && pos - reg < p.reg_bytes[0])
        ptr = reinterpret_cast<T *>(p.reg[0] + (pos - reg));
    };
    if (mapped) {
      rebase(p.a);
      rebase(p.nb);
      rebase(p.xg);
      rebase(p.yg);
      rebase(p.hg);
      rebase(p.pk);
      rebase(p.N);
      if (p.yg_cpu) p.yg_cpu = p.reg0_cpu + (reinterpret_cast<uint8_t *>(p.yg) - p.reg[0]);
    }
    if (card.vc) {
      auto &v = *card.vc;
      rebase(v.x);
      rebase(v.y);
      rebase(v.a);
      rebase(v.q);
      rebase(v.k);
      rebase(v.v);
      rebase(v.o);
      rebase(v.h);
      rebase(v.pix);
      for (auto &slot : v.slot) rebase(slot);
    }
    if (copies) p.copy = m.prompt_copies(card, m.staging_now(), m.copy_count_);
    for (uint32_t key : keys) m.prompt_list(card, key & 0xffff, key >> 16);
  });
}

}  // namespace engine::qwen_family
