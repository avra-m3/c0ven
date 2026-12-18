// NoPE attention. Selection holds logical positions; only the cache accesses translate pages.
#pragma once

#include "models/nemochonk/residency.h"
#include "step.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct MQA {
  static constexpr uint32_t E = 3072, H = 16, D = 256, Q = H * D, budget = 2048;
  static constexpr uint32_t parts = H * (budget / 64) * (D + 2);
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;
  static bool default_fp32_prompt();
  bool fp32_prompt = default_fp32_prompt();

  struct Cache {
    uint16_t *key, *value;  // one BF16 head per physical cell
    const uint32_t *pages;
    uint32_t npp, pool_cells;
  };
  struct Selection {
    uint32_t *cells, *count;  // [row,budget] and [row], prefix length for each query
  };
  struct Scratch {
    float *projection, *part;
    uint16_t *query, *key, *value, *qt, *context;
    float *prompt_context = nullptr;  // [rows,Q] only for fp32_prompt, rounded only after Wo
  };
  struct IndexScratch {
    uint16_t *norm, *query, *key, *weights;  // padded rows of 3072, 512, 128 and 4
    float *scores, *best;                   // rows of pos + rows and budget
  };

  // One contiguous run. The index cache uses the same page table as K/V, 128 BF16 values per cell.
  void select(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos, uint32_t slot,
              const uint16_t *input, Cache cache, uint16_t *index_cache, Selection selected, IndexScratch s,
              float *projection) const;

  void causal(ze::List &list, uint32_t pos, uint32_t rows, Selection selected) const;
  // Prompt attention alone, from transposed queries and populated pages to context or prompt_context.
  void record_prompt(ze::List &list, uint32_t rows, const PromptPlan *prompt, Cache cache,
                     Selection selected, Scratch scratch) const;
  // A prompt run or one decode row. Plans describe a single slot, starting at row zero.
  // counts gives valid rows per XMX tile. Pad input and context to the next eight rows.
  void record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
              const StepPlan *step, const uint16_t *input, Cache cache, Selection selected, Scratch scratch,
              uint16_t *output) const;
};

}  // namespace engine::nemochonk
