// Nano's rows per decode or verification step.
#pragma once

#include <cstdint>

#include "step.h"

namespace engine::nemochonk {

// Nano's split decode, its host miss packets and its planner charge were built and validated for one 8-row XMX tile
// (STEP_NARROW_ROWS); the shared STEP_MAX_ROWS is wider. Its products use the matching common_r8 kernels.
inline constexpr uint32_t kRows = STEP_NARROW_ROWS;
static_assert(kRows <= STEP_MAX_ROWS);

}  // namespace engine::nemochonk
