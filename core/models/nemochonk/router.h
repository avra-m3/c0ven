// Nano's shortcut branch around the mixer. Experts operate on the 768-wide latent rows.
#pragma once

#include "models/nemochonk/hc.h"

namespace engine::nemochonk {

struct Router {
  static constexpr uint32_t E = 3072, latent = 768, experts = 512, used = 10;
  Connections hc;
  float scale;

  struct Selection {
    float *logits;  // [rows,experts]
    int32_t *ids;   // [rows,used], descending biased score
    float *weights; // [rows,used], scaled unbiased probabilities
  };
  struct Batch {
    uint32_t rows;
    const uint32_t *counts;  // live rows in each eight-row tile
    float *projection;       // [8,E]
    const uint32_t *ntok = nullptr;  // total rows for prompt gemm_bf16
  };

  // Layer is the checkpoint mixer number preceding E. BF16 inputs to projections are
  // padded to a multiple of eight rows. read and norm are [rows,E], down is [rows,latent].
  void begin(ze::List &list, uint32_t layer, Batch batch, const uint16_t *pre_mixer, uint16_t *read,
             uint16_t *norm, uint16_t *down, Selection selected) const;
  void gate(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, Selection selected) const;
  // Kept separate so the disk reads can start as soon as gate IDs reach the host.
  void project_input(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, uint16_t *down) const;

  // Apply RMSNorm after the weighted expert sum [rows,latent], then project back to [rows,E].
  void finish(ze::List &list, uint32_t layer, Batch batch, const uint16_t *sum, uint16_t *norm, uint16_t *up) const;
  void project_output(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, uint16_t *up) const;
};

}  // namespace engine::nemochonk
