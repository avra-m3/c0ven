// The context-sized part of a Qwen prompt's attention region.
#pragma once

#include <algorithm>
#include <cstdint>

#include "models/shared/quant_ops.h"

namespace engine::qwen_family {

struct PromptScratch {
  uint64_t bytes, v_offset;

  // p_idx_cand finishes reading scores before any run converts K and V. Each long run attends
  // before the next writes the same pair. The streamed cache's staging stays separate.
  template <class PromptCard>
  void bind(PromptCard &p) const {
    p.kh = reinterpret_cast<uint16_t *>(p.scores);
    p.vh = reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(p.scores) + v_offset);
  }
};

inline PromptScratch prompt_scratch(uint64_t rows, uint64_t context, uint32_t block, uint32_t width,
                                    uint32_t local_heads, uint32_t head_dim) {
  const uint64_t blocks = (context / block + width - 1) / width;
  const uint64_t scores = model_ops::align256(rows * blocks * sizeof(float));
  const uint64_t k = model_ops::align256(context * local_heads * head_dim * sizeof(uint16_t));
  return {std::max(scores, 2 * k), k};
}

}  // namespace engine::qwen_family
