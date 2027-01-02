#include "models/nemochonk/residency.h"
#include "models/nemochonk/migration.h"
#include "load/routing.h"

#include <algorithm>
#include <bitset>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "api/model.h"
#include "load/mxfp8.h"
#include "models/shared/fixed_cache.h"
#include "models/shared/transfer.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/gguf.h"
#include "models/nemochonk/router.h"
#include "load/split.h"
#include "quant.h"
#include "ze/ze.h"

namespace engine::nemochonk {
namespace {

constexpr uint64_t gib = 1ull << 30, slice = 32ull << 20, alignment = 256;
constexpr uint32_t per_layer = Router::experts, slots = Router::used;
constexpr auto planes = ExpertBytes::mxfp4(Router::latent, Experts::hidden);
constexpr uint64_t codes = planes.gate, scales = planes.gate_scales, packed = Experts::slot_bytes;
static_assert(packed == 2 * (codes + scales));
// Each part is a whole number of blocks. An unaligned start adds at most one block.
static_assert(codes % DirectReader::kAlign == 0 && scales % DirectReader::kAlign == 0);
constexpr uint64_t slot_bytes = packed + 4 * DirectReader::kAlign;
constexpr uint64_t scratch_bytes = slice + slice / 16 + 2 * DirectReader::kAlign;
static_assert(slots * packed <= slice);
static_assert((packed / 2) % alignment == 0);
static_assert(gib + routed_layers * per_layer / (gib / packed) * (gib % packed) +
              slots * slot_bytes + scratch_bytes < 3 * gib);

uint64_t host_budget(const ze::Runtime &rt, const std::vector<LayerPlan> &plan, shared::BankRows banks,
                     bool dual, bool hugetlb) {
  if (rt.ncards() != (dual ? 2u : 1u))
    throw std::invalid_argument("Nano residency needs a split for exactly two visible cards or one card without it");
  if (plan.size() != routed_layers || banks.size() != plan.size())
    throw std::invalid_argument("expected 28 Nano MoE layers");
  std::set<uint32_t> seen;
  uint64_t count = 0;
  for (uint32_t i = 0; i < plan.size(); ++i) {
    const auto &p = plan[i];
    const auto width = banks.range(i).count;
    if (p.layer >= draft_layer || width != per_layer || !seen.insert(p.layer).second ||
        uint64_t(p.gpu) + p.host + p.disk != width)
      throw std::invalid_argument("duplicate layer or wrong expert count at layer " + std::to_string(p.layer));
    if (!p.order.empty()) {
      std::bitset<per_layer> ids;
      for (auto id : p.order) ids.set(id);
      if (p.order.size() != per_layer || !ids.all())
        throw std::invalid_argument("invalid expert permutation at layer " + std::to_string(p.layer));
    }
    if (p.owned) count += p.host;
  }
  return hugetlb ? cpu::Arena::piece_budget(gib, packed, count) : 0;
}

void check_span(const Weights &w, const DiskSpan &s, uint64_t bytes, const std::string &name) {
  if (s.shard >= w.paths.size() || !bytes || s.bytes != bytes)
    throw std::runtime_error(name + ": invalid shard or byte count");
  DirectReader::span(s.offset, s.bytes);
}

}  // namespace

std::span<const uint8_t> ResidentExpert::plane(const DiskBacking::Lease &lease, size_t index) const {
  if (index >= 4) throw std::out_of_range("invalid Nano expert plane");
  if (reads().size() == 2) {
    const auto matrix = lease.part(index / 2);
    if (matrix.size() != codes + scales) throw std::invalid_argument("wrong packed expert size");
    return index % 2 ? matrix.last(scales) : matrix.first(codes);
  }
  const auto part = lease.part(index);
  if (part.size() != (index % 2 ? scales : codes)) throw std::invalid_argument("wrong expert plane size");
  return part;
}

ExpertWeights ResidentExpert::cpu_weights(const DiskBacking::Lease *lease) const {
  if (tier == Tier::gpu || (tier == Tier::disk) != bool(lease) || (!lease && !data))
    throw std::invalid_argument("expected host expert or disk lease");
  auto plane = [&](size_t i) {
    if (!lease) return static_cast<const uint8_t *>(data + (i / 2) * (packed / 2) + (i % 2) * codes);
    return this->plane(*lease, i).data();
  };
  ExpertWeights result;
  result.gate = plane(0);
  result.gate_scales = plane(1);
  result.down = plane(2);
  result.down_scales = plane(3);
  return result;
}

ExpertWeights ResidentExpert::cpu_weights_half(uint32_t card, ExpertPartition parts) const {
  if (tier != Tier::host || !data || card >= 2)
    throw std::invalid_argument("expected pre-split two-card host expert");
  const uint8_t *base = data + parts.offset(card);
  const auto plane = parts.part(codes, card);
  ExpertWeights result;
  result.gate = base;
  result.gate_scales = base + plane;
  result.down = base + parts.bytes(card) / 2;
  result.down_scales = result.down + plane;
  return result;
}

static std::string expert_name(uint32_t layer, uint32_t id) {
  return "layers." + std::to_string(layer) + ".experts." + std::to_string(id);
}

static std::array<DiskSpan, 4> expert_spans(const Weights &w, const std::string &base) {
  auto matrix = [&](const std::string &name, uint64_t rows, uint64_t cols) -> const Weight & {
    const auto it = w.tensors.find(name);
    if (it == w.tensors.end()) throw std::runtime_error(name + ": missing expert weight");
    const auto &t = it->second;
    if (t.type != QT_MXFP4 || t.qscale || t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols)
      throw std::runtime_error(name + ": invalid packed expert");
    if (w.gguf) {
      if (t.storage != kGgufMxfp4 || t.scale) throw std::runtime_error(name + ": invalid GGUF expert");
      check_span(w, t.data, codes + scales, name);
      return t;
    }
    if (!t.scale) throw std::runtime_error(name + ": missing scales");
    check_span(w, t.data, codes, name);
    check_span(w, *t.scale, scales, name);
    return t;
  };
  const auto &w1 = matrix(base + ".w1.weight", Experts::hidden, Router::latent);
  const auto &w2 = matrix(base + ".w2.weight", Router::latent, Experts::hidden);
  if (w.gguf) return {w1.data, w2.data, {}, {}};
  return {w1.data, *w1.scale, w2.data, *w2.scale};
}

std::array<DiskSpan, 4> expert_spans(const Weights &w, uint32_t layer, uint32_t id) {
  return expert_spans(w, expert_name(layer, id));
}

void check_split(const SplitTensor &d, const Weight &w) {
  const bool scale = d.name.ends_with(".weight_scale");
  if (w.shape.empty() || !w.shape[0] || (scale && !w.scale && w.storage != kGgufMxfp4))
    throw std::invalid_argument(d.name + ": missing Nano shape or scale");
  const auto rows = w.shape.front();
  const auto bytes = w.plane_bytes(scale);
  const auto unit = scale ? 1 : w.type == QT_MXFP4 ? 16 : w.type == QT_BF16 ? 2 : 4;
  if (w.split != SplitAxis::columns && d.rows == 1 && d.stride == d.row_bytes) {
    if (w.split == SplitAxis::whole && d.row_bytes == bytes) return;
    if (w.split == SplitAxis::rows && rows % 2 == 0 && d.row_bytes == bytes / 2) return;
  } else if (w.split == SplitAxis::columns && w.shape.size() == 2 && bytes % rows == 0 &&
             d.rows == rows && d.stride == bytes / rows && d.stride <= slice && d.stride % 2 == 0 &&
             d.row_bytes == d.stride / 2 && d.row_bytes % unit == 0) {
    return;
  }
  throw std::invalid_argument(d.name + ": invalid Nano split");
}

namespace {
uint64_t padded(uint64_t bytes) {
  return (bytes + alignment - 1) / alignment * alignment;
}

struct Layout {
  uint64_t bytes, stride;  // per card; zero stride means contiguous
};

using Descriptors = std::unordered_map<std::string_view, const SplitTensor *>;

Layout layout(const Descriptors &descriptors, const std::string &name, const Weight &weight) {
  if (descriptors.empty()) return {weight.plane_bytes(), 0};
  const auto it = descriptors.find(name);
  if (it == descriptors.end()) throw std::invalid_argument(name + ": missing Nano split");
  const auto &d = *it->second;
  check_split(d, weight);
  return {d.rows * d.row_bytes, d.stride == d.row_bytes ? 0 : d.stride};
}

using ExpertLayout = std::array<uint64_t, 4>;

ExpertLayout expert_layout(const Descriptors &descriptors, const Weights &w, const std::string &base) {
  ExpertLayout strides{};
  for (size_t i : {0, 2}) {
    const auto name = base + (i ? ".w2.weight" : ".w1.weight");
    const auto &weight = w.tensors.at(name);
    const auto data = layout(descriptors, name, weight);
    const auto scale = layout(descriptors, name + "_scale", weight);
    if (bool(data.stride) != (i == 2) || data.bytes != codes / 2 || scale.bytes != scales / 2 ||
        data.stride != scale.stride * 16)
      throw std::invalid_argument(name + ": inconsistent Nano expert split");
    strides[i] = data.stride;
    strides[i + 1] = scale.stride;
  }
  return strides;
}

void gather_columns(uint8_t *dst, std::span<const uint8_t> src, uint64_t stride, uint32_t card) {
  const auto width = stride / 2;
  split::gather({dst, src.size() / 2}, src, stride, {{0, src.size() / stride}}, {{card * width, width}});
}

using Copies = std::vector<std::unique_ptr<ze::List>>;

void load_trunk(DirectReader &reader, const Copies &copy, uint8_t *scratch, uint8_t *stage,
                const Weight &weight, Layout part, std::array<uint8_t *, 2> dst) {
  const auto &s = weight.data;
  const auto bytes = weight.plane_bytes();
  const bool halves = !part.stride && part.bytes != bytes;
  const bool gguf = weight.storage != UINT32_MAX;
  // A GGUF chunk holds both the source (up to F32) and its BF16 result in the same scratch.
  const auto capacity = gguf ? slice / 4 : slice;
  const auto chunk = weight.transform == Transform::updates ? bytes / 72 :
                     part.stride ? capacity / part.stride * part.stride : capacity;
  for (uint64_t pos = 0; pos < bytes;) {
    const auto limit = halves && pos < part.bytes ? part.bytes : bytes;
    const auto n = std::min(chunk, limit - pos);
    const auto input = gguf ? gguf_slice(weight, pos, n) : DiskSpan{s.shard, s.offset + pos, n};
    const auto *src = reader.read(input.shard, input.offset, input.bytes, scratch);
    if (gguf) {
      auto *out = scratch + slice - capacity;
      restore_trunk(weight, {src, input.bytes}, {out, n});
      src = out;
    }
    if (weight.qscale) {
      // Round in file order before gathering, so every block keeps its original scale.
      const auto &q = *weight.qscale;
      auto *buf = scratch + slice + DirectReader::kAlign;
      const auto *scale = reader.read(q.shard, q.offset + pos / 16, n / 16, buf);
      auto *bf16 = scratch + (src - scratch);
      constexpr uint64_t piece = DirectReader::kPiece;
      static_assert(piece % 64 == 0 && slice % piece == 0);
      // ReadPool catches malformed-block errors on the workers and rethrows on the caller.
      reader.pool().run((n + piece - 1) / piece, [&](uint64_t i) {
        const auto start = i * piece, bytes = std::min(piece, n - start);
        mxfp8_roundtrip({bf16 + start, bytes}, {scale + start / 16, bytes / 16});
      });
    }
    if (!part.stride) std::memcpy(stage, src, n);
    const uint32_t first = halves ? pos / part.bytes : 0;
    const size_t count = halves ? 1 : copy.size();
    shared::transfer_all(count, [&] {
      for (uint32_t card = first; card < first + count; ++card) {
        // Split columns occupy disjoint halves of the source-sized staging buffer.
        auto *data = part.stride ? stage + card * (n / 2) : stage;
        if (part.stride) gather_columns(data, {src, n}, part.stride, card);
        const auto offset = part.stride ? pos / 2 : pos % part.bytes;
        copy[card]->copy(dst[card] + offset, data, part.stride ? n / 2 : n);
      }
    }, [&](size_t c) { copy[first + c]->synchronize(); });
    pos += n;
  }
}

void pack_card(const ResidentExpert &e, const DiskBacking::Lease &lease, const ExpertLayout &strides,
               ExpertPartition parts, uint32_t card, uint8_t *dst) {
  for (size_t j = 0; j < e.spans.size(); ++j) {
    const auto part = e.plane(lease, j);
    const auto n = parts.part(part.size(), card);
    if (const auto stride = strides[j])
      split::gather({dst, n}, part, stride, {{0, part.size() / stride}},
                    {{parts.start(stride, card), parts.part(stride, card)}});
    else
      std::memcpy(dst, part.data() + parts.start(part.size(), card), n);
    dst += n;
  }
}

void load_batch(DirectReader &reader, DiskBacking &backing, const Copies &copy, uint8_t *stage,
                std::span<const ResidentExpert> batch, const ExpertLayout &strides, ExpertPartition parts) {
  const bool gpu = batch.front().tier == Tier::gpu;
  const auto cards = copy.size();
  reader.pool().run(batch.size(), [&](uint64_t i) {
    const auto &e = batch[i];
    const auto lease = backing.acquire(e.reads());
    for (uint32_t card = 0; card < cards; ++card) {
      auto *dst = gpu ? stage + batch.size() * parts.offset(card) + i * parts.bytes(card)
                      : e.data + parts.offset(card);
      pack_card(e, lease, strides, parts, card, dst);
    }
  });
  if (gpu) {
    shared::transfer_all(cards, [&] {
      for (uint32_t card = 0; card < cards; ++card)
        copy[card]->copy(card ? batch.front().data1 : batch.front().data,
                         stage + batch.size() * parts.offset(card), batch.size() * parts.bytes(card));
    }, [&](size_t c) { copy[c]->synchronize(); });
  }
}

}  // namespace

void Residency::report_huge_pages(LoadInfo &info) const {
  info.arena_huge_bytes = pool_.mapped_bytes(HostPoolTag::arena);
  info.huge_pages_mapped_bytes = pool_.total_mapped_bytes();
}

Residency::Residency(ze::Runtime &rt, const Weights &w, const std::vector<LayerPlan> &plan,
                     std::span<const SplitTensor> split, bool hugetlb_arena, bool share_kv,
                     std::shared_ptr<ExpertArena> shared_arena, shared::BankRows rows, uint32_t cut,
                     DirectReader::Handles files, bool deferred)
    : banks(rows.size() ? rows : shared::BankRows(plan.size(), per_layer)),
      dense_width(w.shape.hidden_dim), parts(rt.ncards() == 2, cut), split_host(rt.ncards() == 2),
      host_(std::move(shared_arena)),
      pool_([&]() -> HostPool & {
        const auto budget = host_budget(rt, plan, banks, !split.empty(), hugetlb_arena);
        if (!host_) host_ = std::make_shared<ExpertArena>(budget);
        return host_->pool;
      }()),
      arena_(host_->pieces),
      storage_(w.paths, slots, 1, slot_bytes, w.gguf ? unpack_gguf_mxfp4 : nullptr, DirectReader::kThreads,
               std::move(files)) {
  const auto cards = rt.ncards();
  Descriptors descriptors;
  descriptors.reserve(split.size());
  for (const auto &d : split)
    if (!descriptors.emplace(d.name, &d).second) throw std::invalid_argument(d.name + ": duplicate Nano split");
  ExpertLayout strides{};
  experts.reserve(banks.experts());
  size_t owned = 0;
  for (uint32_t i = 0; i < plan.size(); ++i) {
    const auto &p = plan[i];
    const auto width = banks.range(i).count;
    if (!p.owned) {
      experts.insert(experts.end(), width, ResidentExpert{UINT32_MAX, 0, Tier::disk, nullptr, {}});
      continue;
    }
    rows_by_layer_[p.layer] = banks.range(i);
    ++owned;
    const auto ids = expert_slots(p.order, p.gpu);
    for (uint32_t slot = 0; slot < width; ++slot) {
      const auto id = ids.empty() ? slot : ids[slot];
      const auto tier = shared::TierCounts{p.gpu, p.host, p.disk}.at(slot);
      experts.push_back({p.layer, id, tier, nullptr, expert_spans(w, p.layer, id)});
      if (cards == 2) {
        const auto layout = expert_layout(descriptors, w, expert_name(p.layer, id));
        if (owned == 1 && !slot) strides = layout;
        if (strides != layout) throw std::invalid_argument("inconsistent Nano expert layouts");
      }
      if (tier == Tier::gpu) experts.back().slot = slot;
    }
  }

  if (w.tensors.contains("mtp_linear.weight")) {
    draft_experts.reserve(per_layer);
    for (uint32_t id = 0; id < per_layer; ++id) {
      const auto base = "mtp_" + expert_name(0, id);
      if (cards == 2 && expert_layout(descriptors, w, base) != strides)
        throw std::invalid_argument(base + ": inconsistent Nano draft split");
      draft_experts.push_back({0, id, Tier::gpu, nullptr, expert_spans(w, base), id});
    }
  }
  const auto count = owned * per_layer + draft_experts.size();
  uint64_t payload = 0;
  std::map<std::string, Layout> parts;
  for (const auto &[name, t] : w.tensors) {
    if (t.type == QT_MXFP4) continue;
    if ((t.type != QT_BF16 && t.type != QT_F32) || t.scale || t.shape.empty())
      throw std::runtime_error(name + ": invalid trunk weight");
    uint64_t bytes = t.type == QT_BF16 ? 2 : 4;
    for (auto dim : t.shape) {
      if (!dim || dim > 2 * gib / bytes) throw std::runtime_error(name + ": invalid trunk shape");
      bytes *= dim;
    }
    const auto stored = w.gguf ? ggml_type_bytes(t.storage, t.transform == Transform::retention ? 9 :
                                                bytes / (t.type == QT_BF16 ? 2 : 4)) : bytes;
    check_span(w, t.data, stored, name);
    if (t.qscale) {
      if (t.type != QT_BF16 || t.shape.size() != 2 || t.shape[1] % 32)
        throw std::runtime_error(name + ": invalid MXFP8 projection");
      check_span(w, *t.qscale, bytes / 16, name);
    }
    const auto part = layout(descriptors, name, t);
    payload += part.bytes;
    parts.emplace(name, part);
  }
  if (parts.empty() || parts.size() + count * 2 != w.tensors.size())
    throw std::runtime_error("incomplete Nano weight coverage");
  if (cards == 2 && descriptors.size() != parts.size() + count * 4)
    throw std::invalid_argument("unexpected Nano split tensor");

  cards_ = cards;
  share_kv_ = share_kv;
  payload_bytes_ = payload;
  expert_strides_ = strides;
  layer_plans_ = plan;
  metadata_ = w;
  for (const auto &[name, part] : parts) trunk_parts_.emplace(name, TrunkLayout{part.bytes, part.stride});
  if (!deferred) load_device(rt, true);
}

shared::SwapTables Residency::swap_tables() const {
  return shared::build_swap_tables(banks, [&](uint32_t i, uint32_t id) {
    const auto &e = row(i)[id];
    return std::pair{e.tier, int32_t(e.slot)};
  });
}

void Residency::promote(const ResidentExpert &expert, uint8_t *slot) {
  const auto lease = storage_.promote(expert.reads());
  for (uint32_t c = 0; c < cards_; ++c)
    pack_card(expert, lease, expert_strides_, parts, c, slot + parts.offset(c));
}

void Residency::release_device(ze::Runtime &) {
  if (asleep_) return;
  trunk.clear();
  trunk1.clear();
  device_.clear();
  for (auto &v : vm_cache_floor_) v.clear();
  for (auto &e : experts)
    if (e.tier == Tier::gpu) {
      e.data = nullptr;
      e.data1 = nullptr;
    }
  for (auto &e : draft_experts) {
    e.data = nullptr;
    e.data1 = nullptr;
  }
  asleep_ = true;
}

const std::vector<shared::VmRegion<ze_physical_mem_handle_t>> &Residency::vm_cache_regions(uint32_t card) const {
  return vm_cache_floor_.at(card);
}

void Residency::reload_device(ze::Runtime &rt) {
  if (!asleep_) return;
  asleep_ = false;
  try {
    load_device(rt, false);
  } catch (...) {
    release_device(rt);
    throw;
  }
}

void Residency::bind(ze::Runtime &rt, Rebind *tx) {
  load_device(rt, true, tx);
}

void Residency::load_device(ze::Runtime &rt, bool first, Rebind *tx) {
  const auto cards = cards_;
  auto allocate = [&](uint32_t card, uint64_t bytes) {
    ze::Allocation block(rt, rt.alloc_device(card, bytes, alignment));
    if (!block || reinterpret_cast<uintptr_t>(block.get()) % alignment)
      throw std::runtime_error("invalid Nano device address");
    device_.push_back(std::move(block));
    return device_.back().get();
  };
  std::array<uint64_t, 2> before{};
  // O_DIRECT needs pinnable process pages. The driver's host mapping can reject pread with EFAULT.
  auto scratch = tx ? AlignedBuffer{} : aligned_buffer(scratch_bytes);
  ze::Allocation stage(rt, tx ? nullptr : rt.alloc_host(slice));
  Copies copy;
  for (uint32_t card = 0; card < cards; ++card) {
    before[card] = rt.device_bytes(card);
    copy.push_back(std::make_unique<ze::List>(rt, card, ze::List::immediate, true));
  }
  uint64_t allocated = 0;
  for (auto it = trunk_parts_.begin(); it != trunk_parts_.end();) {
    auto end = it;
    uint64_t size = 0;
    while (end != trunk_parts_.end()) {
      const auto n = padded(end->second.bytes);
      if (size && size + n > gib) break;
      size += n;
      ++end;
    }
    std::array<uint8_t *, 2> dst{};
    for (uint32_t card = 0; card < cards; ++card) dst[card] = allocate(card, size);
    allocated += size;
    for (; it != end; ++it) {
      const auto &[name, part] = *it;
      trunk.emplace(name, dst[0]);
      if (cards == 2) trunk1.emplace(name, dst[1]);
      if (tx) tx->trunk(name, metadata_.tensors.at(name), dst);
      else load_trunk(reader(), copy, scratch.get(), stage.get(), metadata_.tensors.at(name),
                      Layout{part.bytes, part.stride}, dst);
      for (uint32_t card = 0; card < cards; ++card) dst[card] += padded(part.bytes);
    }
  }
  for (uint32_t card = 0; card < cards; ++card)
    if (!rt.binding(card).base && rt.device_bytes(card) - before[card] != allocated)
      throw std::runtime_error("Nano trunk allocation mismatch");
  scratch.reset();

  const bool paged = share_kv_ || rt.binding(0).base;
  if (paged) {
    vm_blk_ = rt.vm_block(0);
    if (!vm_blk_) throw std::runtime_error("Nano share_kv needs nonzero VM block size");
    for (uint32_t card = 1; card < cards; ++card)
      if (rt.vm_block(card) != vm_blk_) throw std::runtime_error("Nano cards disagree on VM block size");
    for (auto &v : vm_cache_floor_) v.clear();
  }
  std::array<shared::FixedCache, 2> slabs;
  if (paged && !share_kv_) {
    uint64_t slots = 0;
    for (const auto &p : layer_plans_)
      if (p.owned) slots += p.gpu;
    for (uint32_t c = 0; c < cards; ++c) slabs[c].reserve(rt, c, slots * parts.bytes(c), vm_blk_);
  }
  uint64_t used_before = 0;
  for (const auto &piece : arena_.pieces()) used_before += piece.used;
  uint64_t gpu = 0, host = 0, disk = 0;
  uint64_t gpu_alloc[2]{};
  auto load_layer = [&](std::span<ResidentExpert> layer, const LayerPlan &p, bool is_target) {
    const auto card_bytes = parts.bytes(0);
    uint8_t *cache = nullptr, *cache1 = nullptr;
    if (paged && is_target) {
      // Both ranks can borrow the same number of KV blocks, but their floors differ.
      const auto largest = std::max(parts.bytes(0), parts.bytes(1));
      for (uint32_t card = 0; card < cards; ++card) {
        auto &bank = vm_cache_floor_[card].emplace_back();
        const auto payload = uint64_t(p.gpu) * parts.bytes(card);
        if (share_kv_) {
          const auto extra = shared::vm_cdiv((layer.size() - p.gpu) * largest, vm_blk_) * vm_blk_;
          bank.fixed = shared::vm_cdiv(payload, vm_blk_) * vm_blk_;
          if (bank.fixed + extra) bank.va = static_cast<uint8_t *>(rt.vm_reserve(card, bank.fixed + extra));
        } else {
          bank = slabs[card].take(payload);
        }
        shared::FixedCache::map(rt, card, bank, vm_blk_);
        gpu_alloc[card] += bank.fixed;
        if (card == 0) cache = bank.va;
        else cache1 = bank.va;
      }
    } else {
      cache = p.gpu ? allocate(0, p.gpu * card_bytes) : nullptr;
      cache1 = p.gpu && cards == 2 ? allocate(1, p.gpu * parts.bytes(1)) : nullptr;
      for (uint32_t c = 0; c < cards; ++c) gpu_alloc[c] += p.gpu * parts.bytes(c);
    }
    if (first) {
      for (auto &e : layer) {
        if (e.tier == Tier::disk) {
          disk += packed;
          continue;
        }
        if (e.tier == Tier::gpu) {
          e.data = cache + e.slot * card_bytes;
          if (cache1) e.data1 = cache1 + e.slot * parts.bytes(1);
          gpu += packed;
        } else {
          e.data = tx ? tx->piece() : arena_.allocate(packed);
          host += packed;
        }
        if (!e.data || reinterpret_cast<uintptr_t>(e.data) % alignment)
          throw std::runtime_error("invalid Nano expert address");
      }
      if (!tx) for (auto range : {layer.first(p.gpu), layer.subspan(p.gpu, p.host)}) {
        while (!range.empty()) {
          const auto n = std::min<size_t>(slots, range.size());
          load_batch(reader(), backing(), copy, stage.get(), range.first(n), expert_strides_, parts);
          range = range.subspan(n);
        }
      }
      // Batched copies need contiguous cache slots. Routing indexes the finished layer by ID.
      if (!p.order.empty())
        std::sort(layer.begin(), layer.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    } else {
      std::vector<ResidentExpert> gpu_slots;
      gpu_slots.reserve(p.gpu);
      for (auto &e : layer) {
        if (e.tier != Tier::gpu) continue;
        e.data = cache + e.slot * card_bytes;
        if (cache1) e.data1 = cache1 + e.slot * parts.bytes(1);
        gpu += packed;
        gpu_slots.push_back(e);
      }
      std::sort(gpu_slots.begin(), gpu_slots.end(), [](const auto &a, const auto &b) { return a.slot < b.slot; });
      std::span<const ResidentExpert> range(gpu_slots);
      while (!range.empty()) {
        const auto n = std::min<size_t>(slots, range.size());
        load_batch(reader(), backing(), copy, stage.get(), range.first(n), expert_strides_, parts);
        range = range.subspan(n);
      }
    }
  };
  if (!draft_experts.empty()) {
    load_layer(draft_experts, {0, per_layer, 0, 0}, false);
    if (tx) tx->draft();
  }
  uint64_t count = draft_experts.size();
  for (uint32_t i = 0; i < layer_plans_.size(); ++i) {
    const auto &p = layer_plans_[i];
    if (p.owned) {
      const auto entries = row(i);
      count += entries.size();
      load_layer(entries, p, true);
      if (tx) tx->bank(i);
    } else if (paged) {
      // Cache and routing tables use global MoE ordinals even on a group that owns a suffix.
      for (uint32_t c = 0; c < cards; ++c) vm_cache_floor_[c].emplace_back();
    }
  }
  // Loading continues on this context, so a failed free must abort it.
  if (stage) rt.free(stage.release());
  if (first) {
    uint64_t used = 0;
    for (const auto &piece : arena_.pieces()) used += piece.used;
    if (used != host + used_before || gpu + host + disk != count * packed)
      throw std::runtime_error("Nano expert residency byte mismatch");
    if (layer_plans_.back().owned) arena_.settle();
  }
  for (uint32_t card = 0; card < cards; ++card) {
    if (!rt.binding(card).base && rt.device_bytes(card) - before[card] != allocated + gpu_alloc[card])
      throw std::runtime_error("Nano GPU residency byte mismatch");
    std::fprintf(stderr, "engine: Nano card %u bytes: trunk payload %" PRIu64 ", padding %" PRIu64
                         ", allocated %" PRIu64 "; packed experts GPU %zu\n",
                 card, payload_bytes_, allocated - payload_bytes_, allocated, parts.part(gpu, card));
  }
  if (first)
    std::fprintf(stderr, "engine: Nano packed experts host %" PRIu64 ", disk %" PRIu64 "; arena mapped %" PRIu64 "\n",
                 host, disk, arena_.pieces().size() * gib);
}

}  // namespace engine::nemochonk
