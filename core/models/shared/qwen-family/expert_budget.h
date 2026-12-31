// One card's cache across all layers and its two prompt staging slots.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "models/shared/kv_vm.h"
#include "quant.h"

namespace engine::qwen_family {

// Both ranks need the same sum. Give the wider resident slice the smaller
// staged slice so that the work skews in opposite directions within the block.
inline uint32_t stage_rank(uint32_t width, uint32_t rank, uint32_t rows, uint32_t total) {
  return width == 2 && rows * 2 != total ? 1 - rank : rank;
}

// Vision and prompt experts run at different times. Both need two slots; only
// the expert kernels can read through the file-format tail.
inline uint64_t staging_bytes(uint64_t experts, uint64_t vision) {
  return 2 * std::max(experts, vision) + (experts ? QUANT_FILE_PAD : 0);
}

struct ExpertBudget {
  uint32_t experts;
  uint64_t per_set, stage_per_expert;  // staging in the largest layer, zero without prompt chunks
  uint64_t vision = 0;
  uint64_t page = 1;  // all fixed banks on a card share the final page rounding

  uint64_t required(uint64_t cached) const {
    const uint64_t slot = (experts - cached) * stage_per_expert;
    return shared::vm_cdiv(cached * per_set, page) * page + staging_bytes(slot, vision);
  }

  uint32_t fit(uint64_t budget, int limit) const {
    uint64_t n = std::min<uint64_t>(experts, budget / per_set);
    if (limit >= 0) n = std::min<uint64_t>(n, limit);
    while (n && required(n) > budget) n--;
    if (required(n) > budget)
      throw std::runtime_error("expert budget is " + std::to_string(budget) + " bytes; cache and prompt staging require " +
                               std::to_string(required(n)) + " bytes");
    return (uint32_t)n;
  }
};

}  // namespace engine::qwen_family
