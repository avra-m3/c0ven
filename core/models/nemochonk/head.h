#pragma once

#include <cstddef>
#include <cstdint>

#include "api/model.h"

namespace engine::nemochonk {

// step returns one entry per row. prompt_runs returns only the scored row of each run.
inline void prompt_head(StepInput input, uint32_t n, auto &result, auto project, auto flush, bool compact = false) {
  const bool score = input == StepInput::prompt_last;
  if (!compact) result.resize(result.size() + n - score);
  if (score)
    project(n - 1);
  else
    flush();  // The head normally submits the final residual and any MTP capture.
}

template <size_t E>
struct HeadBuffers {
  uint16_t *collapsed, *norm;
  size_t rows;

  static size_t padded_rows(uint32_t capacity) { return (capacity + 7) / 8 * 8; }

  void allocate(uint32_t capacity, auto bf) {
    rows = padded_rows(capacity);
    collapsed = bf(rows * E);
    norm = bf(rows * E);
  }

  // A fresh readout starts at zero. Only captured rows can start inside the last
  // XMX tile. mv_xmx_bf16 reads eight rows even for one logit row; collapse is
  // finished, so its scratch can hold the live BF16 rows without changing norm.
  const uint16_t *input(auto &list, uint32_t row, uint32_t live, bool normalized) const {
    if (!normalized) return norm;
    const auto *x = norm + row * E;
    if (row + 8 <= rows) return x;
    list.copy(collapsed, x, live * E * sizeof(uint16_t));
    return collapsed;
  }
};

}  // namespace engine::nemochonk
