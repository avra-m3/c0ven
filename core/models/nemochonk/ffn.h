// Ungated dense FFN or a MoE layer's always-active shared expert.
#pragma once

#include "models/nemochonk/residency.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct FFN {
  static constexpr uint32_t E = 3072, dense = 12288, shared = 4096;
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;

  struct Scratch {
    float *hidden;  // eight rows of the intermediate width, activated in place
    float *down;    // eight rows of E
  };

  // The schedule index of '-' or 'E'. Input and output are BF16 [rows,E]; pad the input
  // to eight rows. counts holds the live row count for each consecutive eight-row tile.
  void record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
              const uint16_t *input, Scratch scratch, uint16_t *output) const;
};

}  // namespace engine::nemochonk
