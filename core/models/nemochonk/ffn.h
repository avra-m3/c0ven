// Ungated dense FFN or a MoE layer's always-active shared expert.
#pragma once

#include "models/nemochonk/residency.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct FFN {
  static constexpr uint32_t E = 3072, shared = 4096;
  ze::Library &lib;
  const Residency &weights;
  uint32_t card;
  static bool default_bf16_hidden();
  bool bf16_hidden = default_bf16_hidden();

  struct Scratch {
    float *hidden;  // tile rows of the intermediate width
    float *down;    // eight rows of E for the FP32 hidden path
    uint16_t *hidden_bf16 = nullptr;  // separate tile required only for BF16 hidden
    uint32_t tile = 8;                // rows capacity of hidden / hidden_bf16 (multiple of 8)
    const uint32_t *ntok = nullptr;   // live rows per tile-sized chunk for prompt gemm_bf16
  };

  // The schedule index of '-' or 'E'. Input and output are BF16 [rows,E]; pad the input
  // to eight rows. counts holds the live row count for each consecutive eight-row tile.
  void record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
              const uint16_t *input, Scratch scratch, uint16_t *output) const;

  // Split intermediate width. Keep W2 in FP32 [rows,E] until the peer sum.
  void record_partial(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                      const uint16_t *input, Scratch scratch, float *partial) const;

  // Write each FP32 partial to both cards before the paired reduction.
  void record_partial_y2(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                         const uint16_t *input, Scratch scratch, float *partial, float *peer_partial) const;

 private:
  void tiles(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
             const uint16_t *input, Scratch scratch, uint16_t *output, float *partial, float *peer = nullptr) const;
};

}  // namespace engine::nemochonk
