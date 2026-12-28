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

// A rounded, nonzero BF16 significand is exact in one of the two E4M3FN ranges.
uint8_t encode(uint16_t value, int scale) {
  const auto sign = uint8_t((value >> 8) & 0x80);
  if (!(value & 0x7fff)) return sign;
  int exponent = (value >> 7) & 255;
  int mantissa = value & 127;
  if (exponent) {
    mantissa += 128;
  } else {
    const int shift = 8 - int(std::bit_width(unsigned(mantissa)));
    exponent = 1 - shift;
    mantissa <<= shift;
  }
  const int biased = exponent - scale + 7;
  // E4M3FN subnormals count units of 2^-9. Exponent 15 still has finite codes 0x78..0x7e.
  if (biased <= 0) return uint8_t(sign | (mantissa >> (5 - biased)));
  return uint8_t(sign | (biased << 3) | ((mantissa >> 4) & 7));
}

template <class Store>
void convert(std::span<const uint8_t> bf16, std::span<const uint8_t> qscale, Store store) {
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
      store(i, round_weight(weight, scale), scale);
    }
  }
}

}  // namespace

void mxfp8_roundtrip(std::span<uint8_t> bf16, std::span<const uint8_t> qscale) {
  convert(bf16, qscale, [&](size_t i, uint16_t rounded, int) {
    std::memcpy(bf16.data() + i, &rounded, sizeof(rounded));
  });
}

void mxfp8_pack(std::span<const uint8_t> bf16, std::span<const uint8_t> qscale,
                std::span<uint8_t> codes, std::span<uint8_t> scales) {
  if (codes.size() != bf16.size() / 2 || scales.size() != bf16.size() / 64)
    throw std::invalid_argument("invalid MXFP8 output sizes");
  convert(bf16, qscale, [&](size_t i, uint16_t rounded, int scale) {
    if (i % 64 == 0) scales[i / 64] = uint8_t(scale);
    codes[i / 2] = encode(rounded, scale);
  });
}

}  // namespace engine
