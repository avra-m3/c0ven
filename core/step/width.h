// Recorded decode lists and grouped products use the smallest compiled width covering the live rows.
#pragma once

#include <cstdint>

#include "step.h"

namespace engine {

inline constexpr uint32_t kStepWidths[] = {1, 2, 3, 4, 6, 8, 12, 16};

inline uint32_t step_width(uint32_t n) {
  for (uint32_t W : kStepWidths)
    if (W >= n) return W;
  return STEP_MAX_ROWS;
}

}  // namespace engine
