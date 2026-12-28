// NoPE attention. Selection holds logical positions; only the cache accesses translate pages.
#pragma once

#include "models/nemochonk/residency.h"
#include "step.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct MQA {
  static constexpr uint32_t E = 3072, H = 16, D = NANO_KV_DIM, Q = H * D, budget = NANO_IDX_TOPK;
  static constexpr uint32_t parts = H * (budget / 64) * (D + 2);
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;
  static bool default_fp32_prompt();
  bool fp32_prompt = default_fp32_prompt();

  struct Cache {
    uint8_t *key, *value;  // one head per physical cell
    const uint32_t *pages;
    uint32_t npp, pool_cells;
    CacheFormat format{};
  };
  struct Selection {
    uint32_t *cells, *count;  // [row,budget] and [row], prefix length for each query
  };
  struct Scratch {
    float *projection, *part;
    uint16_t *query, *key, *value, *qt, *context;
    float *prompt_context = nullptr;  // [rows,local Q width] for fp32_prompt, rounded only after Wo
    float *out = nullptr;  // [rows,E] FP32 Wo partial on two cards
    float *peer_out = nullptr;  // optional peer copy of the FP32 output projection
  };
  struct IndexScratch {
    uint16_t *norm, *query, *key, *weights;  // padded rows of 3072, 512, 128 and 4
    float *scores, *best;                   // scores at longest prefix stride; best at stride budget (single only)
    void *candidates = nullptr;             // two-card rows of budget uint positions then budget float scores
  };

  // Populate history without projecting queries or evaluating attention.
  void store_index(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos,
                   uint32_t slot, const uint16_t *input, Cache cache, uint8_t *index_cache, IndexScratch s,
                   float *projection, const StepPlan *step, const uint32_t *ntok = nullptr) const;
  void store(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
             const StepPlan *step, const uint16_t *input, Cache cache, Scratch s) const;

  // With step, pos is the largest row position. Otherwise rows start at pos in slot. Physical
  // and logical page IDs have the same parity; card p keeps pages 2i+p at local page i.
  // If any prefix exceeds budget on two cards, exchange candidates and call merge before record.
  void select(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos, uint32_t slot,
              const uint16_t *input, Cache cache, uint8_t *index_cache, Selection selected, IndexScratch s,
              float *projection, const StepPlan *step = nullptr, const uint32_t *ntok = nullptr) const;

  void merge(ze::List &list, uint32_t rows, uint32_t pos, Selection selected, const void *local,
             const void *remote, float *scores, const StepPlan *step = nullptr) const;

  void causal(ze::List &list, uint32_t pos, uint32_t rows, Selection selected, const StepPlan *step = nullptr) const;
  // Prompt attention alone, from populated pages. BF16 uses qt; FP8 reads query directly.
  void record_prompt(ze::List &list, uint32_t rows, const PromptPlan *prompt, Cache cache,
                     Selection selected, Scratch scratch) const;
  // One prompt run or a decode step with one row per slot.
  // counts gives valid rows per XMX tile. Pad input and context to the next eight rows.
  // On two cards, use half the query heads, pass null output and reduce scratch.out.
  void record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
              const StepPlan *step, const uint16_t *input, Cache cache, Selection selected, Scratch scratch,
              uint16_t *output) const;
};

}  // namespace engine::nemochonk
