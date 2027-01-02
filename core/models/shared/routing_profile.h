// The sparse on-disk profile uses checkpoint layers, not the flat routing table's bank indices.
#pragma once

#include <iosfwd>

#include "models/shared/banks.h"

namespace engine::shared {

// Blank lines and # comments are allowed. A shipped profile can cover a larger model.
std::vector<uint64_t> read_layer_profile(std::istream &input, const BankLayout &layout, bool allow_superset = false);

// Emit complete rows for banks with observations. Refuse ambiguous layer keys and incorrect spans.
void write_layer_profile(std::ostream &out, const BankLayout &layout, std::span<const uint32_t> counts);

}  // namespace engine::shared
