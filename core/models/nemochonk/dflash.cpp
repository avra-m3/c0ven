// Nano DFlash 2. Reads the target's normalized BF16 inputs, embedding columns and head rows in place.
#include "models/nemochonk/dflash.h"
#include "models/nemochonk/receive.h"

#include "models/nemochonk/dflash_shape.h"

#include <map>
#include <memory>
#include <vector>

#include "models/nemochonk/residency.h"
#include "models/shared/dflash_record.h"
#include "models/shared/dflash_migration.h"
#include "models/shared/draft_vocab.h"
#include "models/shared/kernel_layout.h"
#include "models/shared/trace.h"

namespace engine::nemochonk {

namespace {
constexpr uint32_t tile = 128;

struct Card : shared::DflashCardBuffers {
  uint16_t *captured = nullptr, *prompt_b = nullptr;
  float *logits = nullptr, *prompt = nullptr, *peer = nullptr;
  std::map<uint32_t, std::unique_ptr<ze::List>> context_lists;
  std::map<shared::DflashBlockKey, std::unique_ptr<ze::List>> block_lists;
  std::unique_ptr<ze::List> prompt_list;
  shared::DflashBlockKey last{};
};

}  // namespace

struct Dflash::Impl {
  ze::Runtime &rt;
  ze::Library &lib;
  const Residency &weights;
  const std::string dir;
  const shared::DflashConfig config;
  const shared::DflashShape &shape = config.shape;
  const uint32_t E = shape.embd, V = shape.target_vocab;
  const shared::DraftVocab vocab_map;
  const uint32_t context_event = 2 * shape.layers, embed_event = context_event + 1;
  const size_t batch = size_t(STEP_MAX_ROWS) * E;
  const uint32_t C, capacity, k;
  std::vector<uint32_t> first;
  ze::EventPool events;
  DraftPlan *ctx, *block;
  PromptPlan *packed;
  uint32_t *ids, *indices, *counts;
  float *values, *embed = nullptr, *staged = nullptr;
  std::vector<void *> device;
  std::vector<Card> cards;
  std::vector<uint64_t *> ticks;

  Impl(ze::Runtime &runtime, ze::Library &library, const Residency &target, const Options &o,
       std::string_view pattern, uint32_t embd, uint32_t vocab, Impl *old)
      : rt(runtime), lib(library), weights(target), dir(o.draft_dir),
        config(old ? old->config : read_dflash(dir, pattern, embd, vocab)),
        vocab_map(old ? old->vocab_map : shared::DraftVocab::read(dir, V)),
        C(rt.ncards()),
        capacity(std::max<uint32_t>(o.prompt_chunk, STEP_MAX_ROWS)), k(std::max(o.candidates, shape.selector_top_k)), first(o.slots),
        events(rt, (embed_event + 1) * C) {
    shape.validate_cards(C);
    if (o.trace)
      for (uint32_t c = 0; c < C; ++c) ticks.push_back(static_cast<uint64_t *>(rt.alloc_host(8192 * 8)));
    ctx = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
    block = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
    *ctx = {};
    *block = {};
    packed = static_cast<PromptPlan *>(rt.alloc_host(2 * sizeof(PromptPlan)));
    ids = static_cast<uint32_t *>(rt.alloc_host(STEP_MAX_ROWS * sizeof(uint32_t)));
    const size_t rows = C * STEP_MAX_ROWS;
    indices = static_cast<uint32_t *>(rt.alloc_host(rows * k * sizeof(uint32_t)));
    counts = static_cast<uint32_t *>(rt.alloc_host(rows * sizeof(uint32_t)));
    values = static_cast<float *>(rt.alloc_host(rows * k * sizeof(float)));
    if (C > 1) {
      embed = static_cast<float *>(rt.alloc_host(batch * sizeof(float)));
      if (!lib.peer_access())
        staged = static_cast<float *>(rt.alloc_host(2 * shape.layers * C * batch * sizeof(float)));
    }
  }

  void release() {
    cards.clear();  // destroy lists before releasing their bound addresses
    for (void *p : device) rt.release(p, "Nano DFlash 2");
    device.clear();
  }

  uint64_t device_bytes() const {
    const uint64_t dim = shape.head_dim, qd = shape.heads / C * dim, kd = shape.kv_heads / C * dim;
    const uint64_t ff = shape.ff / C, kp = shape.kp_dim(), feat = shape.feat_dim();
    const uint64_t fixed = 2 * E * feat + 8 * E + 2ull * E * shape.selector_rank;
    const uint64_t layer = 8 * (E + dim) + 32 * E + 4 * kp * E;
    const uint64_t split = 2 * E * (2 * (qd + kd) + 3 * ff);
    const uint64_t rings = 4 * first.size() * shape.ring_len() * kd;
    const uint64_t capture = 2 * feat * capacity;
    // df_load_card scratch, logits, peer exchange and the prompt tile. See nemochonk/draft.py.
    const uint64_t partials = (shape.heads / C) * uint64_t(shape.splits()) * (dim + 2);
    const uint64_t row = 2 * feat + 26 * E + 4 * kp + 14 * qd + 8 * kd + 10 * ff + 4 * partials;
    const uint64_t extra = 4 * (V / C) + (C > 1 ? 8 * C * E : 0);
    const uint64_t prompt = tile * (4 * std::max<uint64_t>(E, 2 * kd) + 2 * E);
    const uint64_t scratch = STEP_MAX_ROWS * (row + extra) + 2 * sizeof(DraftPlan) + prompt;
    return vocab_map.ids.size() * sizeof(uint32_t) + fixed + shape.layers * (layer + split + rings) + capture + std::max<uint64_t>(32u << 20, scratch);
  }

  void load(float *projected, Impl *old = nullptr, shared::Transfer *transfer = nullptr) {
    std::optional<shared::DflashFile> file;
    std::vector<shared::DraftOwner> previous;
    std::vector<std::unique_ptr<ze::List>> readers;
    if (old) {
      first = old->first;
      for (uint32_t c = 0; c < old->C; ++c) {
        readers.push_back(std::make_unique<ze::List>(old->rt, c, ze::List::immediate));
        previous.push_back({old->cards[c], readers.back().get()});
      }
    } else file.emplace(dir, shape);
    cards.resize(C);
    device.reserve(128 * C);
    for (uint32_t c = 0; c < C; c++) {
      auto &d = cards[c];
      const uint64_t before = rt.device_bytes(c);
      ze::List up(rt, c, ze::List::immediate);
      auto upload = [&](const void *src, size_t size) {
        void *p = rt.alloc_device(c, size);
        device.push_back(p);
        if (src) {
          up.copy(p, src, size);
          up.synchronize();
        }
        return p;
      };
      d.load_vocab(vocab_map, c * (V / C), V / C, upload);
      d.projected = projected;
      if (old) shared::df_rebind(d, shape, c, C, first.size(), upload, up, previous, *transfer);
      else shared::df_load_card(d, *file, shape, c, C, (uint32_t)first.size(), upload);
      d.captured = static_cast<uint16_t *>(upload(nullptr, size_t(capacity) * shape.feat_dim() * sizeof(uint16_t)));
      d.logits = static_cast<float *>(upload(nullptr, size_t(STEP_MAX_ROWS) * (V / C) * sizeof(float)));
      if (C > 1 && !staged) {
        d.peer = static_cast<float *>(rt.alloc_usm(c, 2 * C * batch * sizeof(float)));
        device.push_back(d.peer);
      }
      if (capacity > STEP_MAX_ROWS) {
        const size_t width = std::max(E, 2 * d.nkv * shape.head_dim);
        d.prompt = static_cast<float *>(upload(nullptr, tile * width * sizeof(float)));
        d.prompt_b = static_cast<uint16_t *>(upload(nullptr, tile * E * sizeof(uint16_t)));
        d.prompt_list = std::make_unique<ze::List>(rt, c, ze::List::immediate);
      }
      if (rt.device_bytes(c) - before > device_bytes() + rt.binding(c).page)
        throw std::runtime_error("Nano DFlash 2 allocation exceeds its per-card plan");
    }
  }

  // The two embedding column slices become a single [rows, E] activation before the first norm.
  void embedding(ze::List &q, uint32_t c, uint32_t rows, const void *table) {
    auto &d = cards[c];
    const uint32_t width = E / C;
    q.launch(lib.get(c, "nano_dflash", "df_embed"), {table, ids, d.bplan, width, c * width, C > 1 ? embed : d.h, E},
             width / 64, rows, 1, 64);
    if (C > 1) {
      q.signal(events[embed_event * C + c]);
      q.wait({events[embed_event * C + (1 - c)]});
      q.copy(d.h, embed, size_t(rows) * E * sizeof(float));
    }
  }

  void head(ze::List &q, uint32_t c, uint32_t rows, const void *output) {
    auto &d = cards[c];
    auto common = [&](const char *name) {
      return lib.get(c, rows <= STEP_NARROW_ROWS ? "common_r8" : "common", name);
    };
    q.launch(lib.get(c, "nano_dflash", "df_pack_head"), {d.hn, d.bplan, d.xb}, E / 64, rows, 1, 64);
    const uint32_t width = V / C, *n = &d.bplan->nhead;
    if (vocab_map.ids.empty()) {
      const auto mv = kernel_layout::select_mv_xmx(lib.arch(c), width, E, 4u);
      q.launch(common(mv.entry), {output, width, E, E, d.xb, n, d.logits, width, 0u, 1.f, width, mv.ksplit, nullptr},
               mv.groups_n(width), 1, 1, mv.local_x);
    } else if (d.vocab.count)
      q.launch(lib.get(c, "nano_dflash", "df_indexed_head"),
               {output, d.token_ids, c * width, E, d.xb, n, d.logits, width}, d.vocab.count, rows, 1, 128);
    const size_t base = size_t(c) * STEP_MAX_ROWS;
    q.launch(common("topk_rows"), {d.logits, width, d.vocab.count, k, d.vocab.offset, n, indices + base * k,
                                   values + base * k, counts + base}, rows, 1, 1, 1024);
  }

  ze::List &list(uint32_t c, uint32_t rows, uint32_t head_rows = 0) {
    auto &d = cards.at(c);
    if (head_rows) d.last = {rows, head_rows};
    auto &entry = head_rows ? d.block_lists[{rows, head_rows}] : d.context_lists[rows];
    if (entry) return *entry;
    auto q = std::make_unique<ze::List>(rt, c, ze::List::regular);
    const shared::DflashRecorder recorder{lib, shape, "nano_dflash", c, c, C, !ticks.empty()};
    const auto ready = events[context_event * C + c];
    if (!head_rows) {
      q->copy(d.cplan, ctx, sizeof(DraftPlan));
      q->launch(lib.get(c, "nano_dflash", "df_gather"), {d.captured, d.cplan, d.feat}, shape.feat_dim() / 512, rows, 1, 64);
      recorder.record(*q, d, rows, false, events, staged);
      q->signal(ready);
    } else {
      const auto &trunk = c ? weights.trunk1 : weights.trunk;
      q->copy(d.bplan, block, sizeof(DraftPlan));
      if (!ticks.empty()) q->trace(ticks[c], 8192);
      q->wait({ready});
      embedding(*q, c, rows, trunk.at("tok_embeddings.weight"));
      recorder.record(*q, d, rows, true, events, staged, d.peer, d.peer ? cards[1 - c].peer : nullptr);
      head(*q, c, head_rows, trunk.at("output.weight"));
    }
    q->close();
    entry = std::move(q);
    return *entry;
  }

  // A successfully submitted block can still be waiting for a peer whose submission failed.
  void cancel(std::span<ze::List *> contexts, std::span<ze::List *> blocks) noexcept {
    if (ze::queue_stuck()) return;
    try {
      if (!blocks.empty())
        for (uint32_t i = 0; i < events.size(); i++)
          if (i / C != context_event && i % C < C - blocks.size()) ZE_CHECK(zeEventHostSignal(events[i]));
      for (auto *q : blocks) q->synchronize();
      for (auto *q : contexts) q->synchronize();
    } catch (...) {
      ze::mark_stuck();
    }
  }

  shared::DfCandidates submit(std::span<const shared::DfBlock> blocks) {
    const shared::DflashPassConfig cfg{C, (uint32_t)first.size(), shape.sliding_window, config.mask_token, config.is_causal, first};
    const shared::DflashCandidateView cand{vocab_map, C, k, indices, values, counts};
    return shared::df_submit_pass(
        cfg, ctx->nrows, *block, blocks, cand, [&](uint32_t r, int32_t token) { ids[r] = (uint32_t)token; },
        [&](bool empty) {
          for (uint32_t i = 0; i < events.size(); i++) ZE_CHECK(zeEventHostReset(events[i]));
          if (empty)
            for (uint32_t c = 0; c < C; c++) ZE_CHECK(zeEventHostSignal(events[context_event * C + c]));
        },
        [&](uint32_t c, uint32_t rows) -> ze::List & { return list(c, rows); },
        [&](uint32_t c, shared::DflashBlockKey key) -> ze::List & { return list(c, key.width, key.head_width); },
        [&](auto contexts, auto submitted) { cancel(contexts, submitted); });
  }

  // A confirmed prompt run is contiguous in captured. Project it in tiles without a step-sized gather per tile.
  void prompt(uint32_t row, uint32_t n, const StepIn &start) {
    packed[0] = {};
    shared::df_pack_prompt(packed, 0, {n, start.pos, start.slot, 0}, n, shape.sliding_window);
    for (uint32_t c = 0; c < C; c++) {
      auto &d = cards.at(c);
      auto &q = *d.prompt_list;
      const shared::DflashRecorder recorder{lib, shape, "nano_dflash", c, c, C, !ticks.empty()};
      recorder.prompt(q, d, packed, n, d.captured + size_t(row) * shape.feat_dim(), d.prompt, d.prompt_b);
    }
    for (auto &d : cards) d.prompt_list->synchronize();
  }
};

Dflash::Dflash(ze::Runtime &rt, ze::Library &lib, const Residency &weights, const Options &options,
               std::string_view pattern, uint32_t embd, uint32_t vocab, Dflash *old, shared::Drain *drain) {
  if (bool(old) != bool(drain)) throw std::invalid_argument("incomplete Nano draft transition");
  if (old) drain->host(old->impl_->vocab_map.ids.size() * sizeof(uint32_t));
  impl_ = std::make_unique<Impl>(rt, lib, weights, options, pattern, embd, vocab, old ? old->impl_.get() : nullptr);
  full_vocabulary = impl_->vocab_map.ids.empty();
  if (old) {
    shared::df_rebind_selector(selector, old->selector, rt, *drain);
    impl_->load(selector.projected, old->impl_.get(), &drain->transfer);
  } else {
    selector = shared::df_load_selector(impl_->dir, impl_->shape, vocab, rt);
    reload_device();
  }
}

void Dflash::peer_buffers(PeerBuffers &buffers) {
  for (uint32_t c = 0; c < 2; ++c) {
    auto &d = impl_->cards[c];
    d.block_lists.clear();
    buffers.add(c, d.peer, &impl_->device);
  }
}

Dflash::~Dflash() { release_device(); }

std::span<const uint32_t> Dflash::taps() const { return impl_->config.target_layer_ids; }

uint32_t Dflash::window() const { return impl_->shape.sliding_window; }

void Dflash::release_device() { impl_->release(); }

std::vector<TraceRow> Dflash::trace(uint32_t card) const {
  if (impl_->ticks.empty() || card >= impl_->cards.size()) return {};
  const auto &d = impl_->cards[card];
  if (!d.last.width) return {};
  return shared::trace_rows(*d.block_lists.at(d.last), impl_->ticks[card], impl_->rt.cards()[card]);
}

void Dflash::reload_device() {
  if (!impl_->cards.empty()) throw std::logic_error("Nano DFlash 2 is already loaded");
  try {
    impl_->load(selector.projected);
  } catch (...) {
    release_device();
    throw;
  }
}

void Dflash::capture(ze::List &q, uint32_t card, uint32_t layer, const uint16_t *normalized, uint32_t rows,
                     uint32_t row0) {
  const auto taps = this->taps();
  const auto tap = std::ranges::find(taps, layer);
  if (tap == taps.end() || !rows) return;
  if (row0 > impl_->capacity || rows > impl_->capacity - row0)
    throw std::out_of_range("Nano DFlash 2 capture past the target pass");
  const uint32_t E = impl_->E, stride = impl_->shape.feat_dim();
  auto *dst = impl_->cards.at(card).captured + size_t(row0) * stride + (tap - taps.begin()) * E;
  q.copy_rows(dst, stride * sizeof(uint16_t), normalized, E * sizeof(uint16_t), E * sizeof(uint16_t), rows);
}

void Dflash::df_start(uint32_t slot, uint32_t first) { impl_->first.at(slot) = first; }

shared::DfCandidates Dflash::df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                          std::span<const shared::DfBlock> blocks) {
  shared::df_gather_context(*impl_->ctx, view, runs, impl_->capacity, tile,
                            [&](uint32_t src, uint32_t n, const StepIn &row) { impl_->prompt(src, n, row); },
                            [&] { impl_->submit({}); });
  return impl_->submit(blocks);
}

}  // namespace engine::nemochonk
