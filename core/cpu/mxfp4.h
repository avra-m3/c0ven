// CPU expert products with separate MXFP4 code and scale planes.
#pragma once

#include <cstdint>

namespace engine {

// k is a positive multiple of 32. Write k/32 blocks to dst, each 32 signed bytes followed by the
// float scale max|x|/127. Codes round to nearest with ties away from zero.
void mxfp4_quantize(const float *x, void *dst, uint32_t k);

// Write count (1..16) dots of one weight row against the k-value rows a[i] from mxfp4_quantize.
// codes holds k/2 bytes, low nibble first; scales holds k/32 E8M0 bytes. Neither needs alignment.
void mxfp4_dot(uint32_t k, const uint8_t *codes, const uint8_t *scales, const void *const *a, uint32_t count, float *out);

}  // namespace engine
