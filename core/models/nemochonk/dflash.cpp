// Nano DFlash 2. Reads the target's normalized BF16 inputs, embedding columns and head rows in place.
#include "models/nemochonk/dflash_shape.h"

#include <map>
#include <memory>
#include <vector>

#include "models/nemochonk/gemm.h"
#include "models/nemochonk/residency.h"
#include "models/shared/dflash_record.h"

namespace engine::nemochonk {

namespace {
constexpr uint32_t E = DF_EMBD, V = nano_dflash.target_vocab, tile = 128;
constexpr uint32_t context_event = 2 * DF_LAYERS, embed_event = context_event + 1;
constexpr size_t batch = size_t(STEP_MAX_ROWS) * E;
constexpr size_t scratch = 32u << 20;  // engine/models/nemochonk/draft.py:dflash_working

// Bound df_load_card at full width, plus both peer slots, logits and the prompt tile.
constexpr size_t qd = DF_H * DF_D, kd = DF_KV * DF_D;
constexpr size_t floats = 5 * E + DF_KP + 3 * qd + 2 * kd + DF_H * DF_SPLITS * DF_PART + 2 * DF_FF;
constexpr size_t bf16 = DF_FEAT + 3 * E + qd + DF_FF;
constexpr size_t step = STEP_MAX_ROWS * (4 * (floats + V) + 2 * bf16) + 2 * sizeof(DraftPlan);
static_assert(step + 4 * batch * sizeof(float) + 6 * tile * E <= scratch,
              "raise the Nano DFlash scratch allowance in both planners");

struct Card : shared::DflashHalfCard {
  uint16_t *captured = nullptr, *prompt_b = nullptr;
  float *logits = nullptr, *prompt = nullptr, *peer = nullptr;
  std::map<uint32_t, std::unique_ptr<ze::List>> context_lists;
  std::map<shared::DflashBlockKey, std::unique_ptr<ze::List>> block_lists;
  std::unique_ptr<ze::List> prompt_list;
};

}  // namespace

uint64_t Dflash::device_bytes(uint32_t cards, uint32_t slots, uint32_t prompt_chunk) {
  nano_dflash.validate_cards(cards);
  // Replicated fc, norms and convolutions; attention and MLP products split by heads and intermediate row.
  const uint64_t fixed = 2ull * E * DF_FEAT + 8 * E;
  const uint64_t layer = 8 * (E + DF_D) + 32 * E + 4ull * DF_KP * E;
  const uint64_t split = 2ull * E * (2 * (DF_H + DF_KV) * DF_D + 3 * DF_FF);
  const uint64_t rings = 4ull * slots * DF_RING * DF_KV * DF_D;
  const uint64_t capture = 2ull * DF_FEAT * std::max<uint32_t>(prompt_chunk, STEP_MAX_ROWS);
  return fixed + DF_LAYERS * (layer + (split + rings) / cards) + capture + scratch;
}

struct Dflash::Impl {
  ze::Runtime &rt;
  ze::Library &lib;
  const Residency &weights;
  const std::string dir;
  const shared::DflashConfig config;
  const uint32_t C, capacity, k;
  std::vector<uint32_t> first;
  ze::EventPool events;
  DraftPlan *ctx, *block;
  PromptPlan *packed;
  uint32_t *ids, *indices, *counts;
  float *values, *embed = nullptr, *staged = nullptr;
  std::vector<void *> device;
  std::vector<Card> cards;

  Impl(ze::Runtime &runtime, ze::Library &library, const Residency &target, const Options &o)
      : rt(runtime), lib(library), weights(target), dir(o.draft_dir), config(read_dflash(dir)), C(rt.ncards()),
        capacity(std::max<uint32_t>(o.prompt_chunk, STEP_MAX_ROWS)), k(o.candidates), first(o.slots),
        events(rt, (embed_event + 1) * C) {
    nano_dflash.validate_cards(C);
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
        staged = static_cast<float *>(rt.alloc_host(2 * DF_LAYERS * C * batch * sizeof(float)));
    }
  }

  void release() {
    cards.clear();  // destroy lists before releasing their bound addresses
    for (void *p : device) rt.release(p, "Nano DFlash 2");
    device.clear();
  }

  void load() {
    const shared::DflashFile file(dir, nano_dflash);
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
      shared::df_load_card<uint16_t, DF_LAYERS>(d, file, nano_dflash, c, C, DF_RING, (uint32_t)first.size(),
                                                DF_H / C * DF_SPLITS * DF_PART, upload);
      d.captured = static_cast<uint16_t *>(upload(nullptr, size_t(capacity) * DF_FEAT * sizeof(uint16_t)));
      d.logits = static_cast<float *>(upload(nullptr, size_t(STEP_MAX_ROWS) * (V / C) * sizeof(float)));
      if (C > 1 && !staged) d.peer = static_cast<float *>(upload(nullptr, 2 * C * batch * sizeof(float)));
      if (capacity > STEP_MAX_ROWS) {
        d.prompt = static_cast<float *>(upload(nullptr, tile * E * sizeof(float)));
        d.prompt_b = static_cast<uint16_t *>(upload(nullptr, tile * E * sizeof(uint16_t)));
        d.prompt_list = std::make_unique<ze::List>(rt, c, ze::List::immediate);
      }
      if (rt.device_bytes(c) - before > device_bytes(C, (uint32_t)first.size(), capacity))
        throw std::runtime_error("Nano DFlash 2 allocation exceeds its per-card plan");
    }
  }

  // The two embedding column slices become a single [rows, E] activation before the first norm.
  void embedding(ze::List &q, uint32_t c, uint32_t rows, const void *table) {
    auto &d = cards[c];
    const uint32_t width = E / C;
    q.launch(lib.get(c, "nano_dflash", "df_embed"), {table, ids, d.bplan, width, c * width, C > 1 ? embed : d.h},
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
    q.launch(common("mv_xmx_bf16"), {output, width, E, E, d.xb, n, d.logits, width, 0u, 1.f, width, 4u, nullptr},
             width / 16, 1, 1, 64);
    const size_t base = size_t(c) * STEP_MAX_ROWS;
    q.launch(common("topk_rows"), {d.logits, width, width, k, c * width, n, indices + base * k,
                                   values + base * k, counts + base}, rows, 1, 1, 1024);
  }

  ze::List &list(uint32_t c, uint32_t rows, uint32_t head_rows = 0) {
    auto &d = cards.at(c);
    auto &entry = head_rows ? d.block_lists[{rows, head_rows}] : d.context_lists[rows];
    if (entry) return *entry;
    auto q = std::make_unique<ze::List>(rt, c, ze::List::regular);
    const shared::DflashRecorder recorder{lib, nano_dflash, "nano_dflash", c, c, C, DF_SPLITS, DF_ATTN_HEADS};
    const auto ready = events[context_event * C + c];
    if (!head_rows) {
      q->copy(d.cplan, ctx, sizeof(DraftPlan));
      q->launch(lib.get(c, "nano_dflash", "df_gather"), {d.captured, d.cplan, d.feat}, DF_FEAT / 512, rows, 1, 64);
      recorder.record(*q, d, rows, false, events, staged);
      q->signal(ready);
    } else {
      const auto &trunk = c ? weights.trunk1 : weights.trunk;
      q->copy(d.bplan, block, sizeof(DraftPlan));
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
    const shared::DflashPassConfig cfg{C, (uint32_t)first.size(), window, config.mask_token, config.is_causal, first};
    const shared::DflashCandidateView cand{C, k, indices, values, counts};
    return shared::df_submit_pass(
        cfg, ctx->nrows, *block, blocks, cand, [&](uint32_t r, int32_t token) { ids[r] = (uint32_t)token; },
        [&](bool empty) {
          for (uint32_t i = 0; i < events.size(); i++) ZE_CHECK(zeEventHostReset(events[i]));
          if (empty)
            for (uint32_t c = 0; c < C; c++) ZE_CHECK(zeEventHostSignal(events[context_event * C + c]));
        },
        [&](uint32_t c, uint32_t rows) -> ze::List & { return list(c, rows); },
        [&](uint32_t c, shared::DflashBlockKey key) -> ze::List & { return list(c, key.width, key.head_width); },
        shared::DflashIdentityMap{}, [&](auto contexts, auto submitted) { cancel(contexts, submitted); });
  }

  // A confirmed prompt run is contiguous in captured. Project it in tiles without a step-sized gather per tile.
  void prompt(uint32_t row, uint32_t n, const StepIn &start) {
    packed[0] = {n, 0, 0, 0};
    packed[1] = {n, start.pos, start.slot, 0};
    for (uint32_t c = 0; c < C; c++) {
      auto &d = cards.at(c);
      auto &q = *d.prompt_list;
      const auto *count = &packed->n;
      const uint32_t qd = d.nq * DF_D, kd = d.nkv * DF_D;
      auto df = [&](const char *name) { return lib.get(c, "nano_dflash", name); };
      project_bf16(q, lib, c, d.fc, E, DF_FEAT, n, nullptr, count, d.captured + size_t(row) * DF_FEAT,
                   d.prompt, E, nullptr);
      q.launch(df("df_norm"), {d.prompt, d.hnorm, count, nullptr, d.prompt_b}, n, 1, 1, 256);
      for (auto &ly : d.layers) {
        project_bf16(q, lib, c, ly.qkv + size_t(qd) * E, 2 * kd, E, n, nullptr, count, d.prompt_b,
                     d.prompt, 2 * kd, nullptr);
        q.launch(df("df_prep"), {nullptr, d.prompt, d.prompt + kd, 2 * kd, nullptr, ly.qn, ly.kn, 0u, d.nkv,
                                 ly.rk, ly.rv, nullptr, packed}, d.nkv, n, 1, DF_D);
      }
    }
    for (auto &d : cards) d.prompt_list->synchronize();
  }
};

Dflash::Dflash(ze::Runtime &rt, ze::Library &lib, const Residency &weights, const Options &options)
    : impl_(std::make_unique<Impl>(rt, lib, weights, options)) {
  reload_device();
}

Dflash::~Dflash() { release_device(); }

void Dflash::release_device() { impl_->release(); }

void Dflash::reload_device() {
  if (!impl_->cards.empty()) throw std::logic_error("Nano DFlash 2 is already loaded");
  try {
    impl_->load();
  } catch (...) {
    release_device();
    throw;
  }
}

void Dflash::capture(ze::List &q, uint32_t card, uint32_t layer, const uint16_t *normalized, uint32_t rows,
                     uint32_t row0) {
  const auto tap = std::ranges::find(taps, layer);
  if (tap == taps.end() || !rows) return;
  if (row0 > impl_->capacity || rows > impl_->capacity - row0)
    throw std::out_of_range("Nano DFlash 2 capture past the target pass");
  auto *dst = impl_->cards.at(card).captured + size_t(row0) * DF_FEAT + (tap - taps.begin()) * E;
  q.copy_rows(dst, DF_FEAT * sizeof(uint16_t), normalized, E * sizeof(uint16_t), E * sizeof(uint16_t), rows);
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
