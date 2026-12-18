// Short prompt calibration for both routed replays.
#pragma once

#include "models/nemochonk/placement.h"

namespace engine::nemochonk {

// Set the planner rows' order from the 27 prompt rows of short_ref (router ref.bin).
// Throws on an invalid plan, trace or read error.
void apply_placement(std::vector<LayerPlan> &plan, const char *short_ref);

}  // namespace engine::nemochonk
