#pragma once

#include <cstddef>
#include <cstdint>

namespace engine::nemochonk {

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
