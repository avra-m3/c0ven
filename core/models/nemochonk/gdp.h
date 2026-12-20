// GDP. Each slot and mixer owns its history and state; projections share scratch.
#pragma once

#include "models/nemochonk/residency.h"
#include "step.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct GDP {
  static constexpr uint32_t heads = 24, updates = 3, key = 128, value = 64;
  static constexpr uint32_t E = 3072, Q = heads * key, V = heads * value, C = Q + updates * (Q + V);
  static constexpr uint32_t state_size = V * key;
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;

  struct Cache {
    uint16_t *history;  // [3,local channels], oldest first, Q|K|V within each row
    float *state;       // [local heads,value,key]
    const StepPlan *step = nullptr;
    uint64_t slot_bytes = 0;
    uint16_t *window_history = nullptr;
    float *window_state = nullptr;
  };
  struct Scratch {
    float *m, *z, *a, *b, *u, *gb, *raw, *out;
    uint16_t *projected, *gated;
    // Optional chunked WY XMX scratch for prompt (capacity >= 3 * rows steps).
    uint16_t *wy_u16 = nullptr, *wy_w16 = nullptr, *wy_u = nullptr, *wy_raw16 = nullptr, *wy_kt16 = nullptr;
    float *wy_gb = nullptr, *wy_gam = nullptr;
    uint32_t wy_max_chunks = 0;
    // Optional BF16 direct peer-write targets for two-card prompt Wo (gemm_bf16 Y2).
    uint16_t *out_bf16 = nullptr, *peer_bf16 = nullptr;
  };

  // Input, gated and output have capacity rounded up to eight rows. counts holds the number
  // of valid rows in each tile. The prompt plan and counts must live through command completion.
  // On two cards, pass null output and sum the two FP32 s.out rows before rounding.
  void record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
              const uint16_t *input, Cache cache, Scratch s, uint16_t *output) const;
};

}  // namespace engine::nemochonk
