// Load-time MXFP8 conversion and packing for BF16 projections.
#pragma once

#include <cstdint>
#include <span>

namespace engine {

// Round finite BF16 weights in place to saturated E4M3FN, nearest even, then restore the scale.
// Each 32 weights take one positive normal power-of-two F32 scale. Both byte spans may be unaligned.
// Throws on incomplete blocks, invalid values or BF16 overflow.
void mxfp8_roundtrip(std::span<uint8_t> bf16, std::span<const uint8_t> qscale);

// Quantize finite BF16 weights with positive normal power-of-two F32 block scales (1 per 32 weights)
// into packed E4M3FN code bytes (1 byte/weight) and UE8M0 scale bytes (1 byte/32 weights).
// Same rounding and errors as mxfp8_roundtrip. Supply disjoint spans; throws on wrong output sizes.
void mxfp8_pack(std::span<const uint8_t> bf16, std::span<const uint8_t> qscale,
                std::span<uint8_t> codes, std::span<uint8_t> scales);

}  // namespace engine
