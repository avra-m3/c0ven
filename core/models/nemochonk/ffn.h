// Ungated dense FFN or a MoE layer's always-active shared expert.
#pragma once

#include <algorithm>

#include "models/nemochonk/residency.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct FFN {
  static constexpr uint32_t E = 3072, shared = 4096, tile = 1024;
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;

  static constexpr size_t tile_count(size_t rows) { return (rows + tile - 1) / tile; }

  // Matvec consumes eight-row counts, GEMM one count per intermediate tile.
  static void set_counts(uint32_t rows, uint32_t *counts, uint32_t *tile_counts) {
    for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
    for (uint32_t r = 0; r < rows; r += tile) tile_counts[r / tile] = std::min(tile, rows - r);
  }

  struct Scratch {
    uint16_t *hidden;  // [tile, local intermediate width]
    const uint32_t *ntok = nullptr;  // live rows per prompt tile

    // A short tail uses matvec, not the second GEMM destination.
    bool peer_prompt(uint32_t rows) const {
      return rows > 8 && ntok && (rows % tile == 0 || rows % tile > 8);
    }
  };

  // The schedule index of '-' or 'E'. Input and output are BF16 [rows,E]; pad the input
  // to eight rows. counts holds the live row count for each consecutive eight-row tile.
  void record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
              const uint16_t *input, Scratch scratch, uint16_t *output) const;

  // Split the intermediate width. Keep W2 in FP32 [rows,E] until the peer sum.
  // A non-null peer_partial receives the same output on the other card.
  void record_partial(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                      const uint16_t *input, Scratch scratch, float *partial, float *peer_partial = nullptr) const;

 private:
  void tiles(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
             const uint16_t *input, Scratch scratch, uint16_t *output, float *partial,
             float *peer_partial) const;
};

}  // namespace engine::nemochonk
