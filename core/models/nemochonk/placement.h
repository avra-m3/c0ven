// Single-card Nano placement from the shared memory plan and routing counts.
#pragma once

#include <span>

#include "models/nemochonk/residency.h"

namespace engine::nemochonk {

// Set order in the 28 planner rows (ascending checkpoint layer). Borrow prompt
// routing counts [plan row][expert ID]. A nonnegative limit caps GPU slots per
// layer. Throws on an invalid plan, limit or count shape.
void apply_placement(std::vector<LayerPlan> &plan, std::span<const uint32_t> counts, int32_t limit = -1);

}  // namespace engine::nemochonk
