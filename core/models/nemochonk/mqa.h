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
  };

  void causal(ze::List &list, uint32_t pos, uint32_t rows, Selection selected) const;
  // A prompt run or one decode row. Plans describe a single slot, starting at row zero.
  // counts gives valid rows per XMX tile. Pad input and context to the next eight rows.
  void record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
              const StepPlan *step, const uint16_t *input, Cache cache, Selection selected, Scratch scratch,
              uint16_t *output) const;
};

}  // namespace engine::nemochonk
