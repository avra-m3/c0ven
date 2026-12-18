// Load-time MXFP8 conversion for BF16 projections.
#pragma once

#include <cstdint>
#include <span>

namespace engine {

// Round finite BF16 weights in place to saturated E4M3FN, nearest even, then restore the scale.
// Each 32 weights take one positive normal power-of-two F32 scale. Both byte spans may be unaligned.
// Throws on incomplete blocks, invalid values or BF16 overflow.
void mxfp8_roundtrip(std::span<uint8_t> bf16, std::span<const uint8_t> qscale);

}  // namespace engine
