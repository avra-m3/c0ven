#include "load/mxfp8.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace engine {
namespace {

uint16_t round_weight(uint16_t bits, int scale) {
  const int sign = bits & 0x8000, magnitude = bits & 0x7fff;
  const int exponent = magnitude >> 7;
  if (exponent == 255) throw std::runtime_error("nonfinite MXFP8 source weight");

  // A power-of-two scale moves the E4M3FN limits without changing the significand.
  // The largest magnitude is 1.75 * 2^8. Subnormals share a step of 2^-9.
  const int limit = ((scale + 8) << 7) + 96;
  if (magnitude >= limit) return sign | limit;
  // Keep four significant bits, also for a BF16 subnormal with no implicit bit.
  const int precision_shift = exponent ? 4 : int(std::bit_width(unsigned(magnitude))) - 4;
  const int shift = std::max(precision_shift, scale - std::max(exponent, 1) - 2);
  if (shift > 8) return sign;
  if (shift <= 0) return bits;

  // Round the significand including the implicit bit. A carry advances the BF16 exponent.
  const int mantissa = (bits & 127) + (exponent ? 128 : 0);
  const int step = 1 << shift;
  const int rounded = (mantissa + step / 2 - 1 + ((mantissa >> shift) & 1)) & -step;
  if (!rounded) return sign;
  const int result = magnitude - mantissa + rounded;
  if (result >= 0x7f80) throw std::runtime_error("MXFP8 weight overflows BF16");
  return sign | result;
}

}  // namespace

void mxfp8_roundtrip(std::span<uint8_t> bf16, std::span<const uint8_t> qscale) {
  if (bf16.size() % 64 || qscale.size() != bf16.size() / 16)
    throw std::invalid_argument("expected one F32 scale per 32 BF16 weights");
  for (size_t pos = 0; pos < bf16.size(); pos += 64) {
    uint32_t bits;
    std::memcpy(&bits, qscale.data() + pos / 16, sizeof(bits));
    const int scale = bits >> 23;
    if (!scale || scale >= 255 || (bits & 0x7fffff))
      throw std::runtime_error("expected a positive normal power-of-two MXFP8 scale");
    for (size_t i = pos; i < pos + 64; i += 2) {
      uint16_t weight;
      std::memcpy(&weight, bf16.data() + i, sizeof(weight));
      weight = round_weight(weight, scale);
      std::memcpy(bf16.data() + i, &weight, sizeof(weight));
    }
  }
}

}  // namespace engine
