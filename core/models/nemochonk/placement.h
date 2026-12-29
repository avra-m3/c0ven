// Nano placement from the shared memory plan and routing counts.
#pragma once

#include <iosfwd>
#include <span>
#include <string_view>

#include "models/nemochonk/residency.h"

namespace engine::nemochonk {

// The checked mixer schedule puts each E directly after its checkpoint layer.
shared::BankLayout bank_layout(std::string_view pattern, bool draft);

// Read target rows and leave the stream at the optional rank splits. Reject missing or invalid rows.
std::vector<LayerPlan> read_placement(std::istream &input, const shared::BankLayout &banks, int32_t limit);

// Set order in the 28 planner rows (ascending checkpoint layer). Borrow prompt
// routing counts [plan row][expert ID]. A nonnegative limit caps GPU slots per
// layer. Throws on an invalid plan, limit or count shape.
void apply_placement(std::vector<LayerPlan> &plan, std::span<const uint32_t> counts, int32_t limit = -1);

}  // namespace engine::nemochonk
