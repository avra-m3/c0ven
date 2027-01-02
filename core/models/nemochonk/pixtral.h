// Pixtral over borrowed BF16 matrices. Rows are contiguous, outer dimension first.
#pragma once

#include <cstdint>
#include <vector>

#include "ggml.h"
#include "util/parallel.h"

namespace engine::nemochonk {

struct Pixtral {
  static constexpr uint32_t patch = 14, pixels = 3 * patch * patch, limit = 1024;
  static constexpr float means[] = {.48145466f, .4578275f, .40821073f};
  static constexpr float stds[] = {.26862954f, .26130258f, .27577711f};
  using Weight = const ggml_bf16_t *;

  struct Layer {
    Weight attn_norm, q, k, v, out, ffn_norm, gate, up, down;
  };
  uint32_t width = 2048, heads = 16, hidden = 6144, output = 3072;
  Weight conv = nullptr, pre = nullptr, post = nullptr, merger = nullptr, in = nullptr, out = nullptr;
  std::vector<Layer> layers;

  // Cosine and sine of each adjacent pair in patch order, shared with the card pass.
  static std::vector<float> rotations(uint32_t n, uint32_t gw, uint32_t head);

  // Input: 2x2 windows, each four CHW patches, both in row-major order. Output: one BF16 row per window.
  std::vector<uint16_t> encode(const uint8_t *rgb, uint32_t gh, uint32_t gw, Pool &pool) const;
};

}  // namespace engine::nemochonk
