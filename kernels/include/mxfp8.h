// Finite E4M3FN codes scaled by powers of two (UE8M0, bias 127).
#ifndef KERNELS_INCLUDE_MXFP8_H
#define KERNELS_INCLUDE_MXFP8_H

#include "builtins.h"

static inline float e4m3fn_to_f32(uchar code, uchar scale) {
  const uint mag = code & 127u;
  const float value = mag < 8u ? (float)mag * 0x1p-9f : as_float((mag + (120u << 3)) << 20);
  const float scaled = value * as_float((uint)scale << 23);
  return as_float(as_uint(scaled) | ((uint)(code & 128u) << 24));
}

static inline float16 e4m3fn_expand(uchar16 codes, uchar scale) {
  const uint16 mag = convert_uint16(codes & (uchar)127);
  const float16 values = select(as_float16((mag + (120u << 3)) << 20), convert_float16(mag) * 0x1p-9f, mag < 8u);
  const uint16 sign = convert_uint16(codes & (uchar)128) << 24;
  return as_float16(as_uint16(values * as_float((uint)scale << 23)) | sign);
}

static inline ushort16 e4m3fn_expand_bf16(uchar16 codes, uchar scale) {
  const uint16 u = as_uint16(e4m3fn_expand(codes, scale));
  return convert_ushort16((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// The largest finite magnitude is 448 = 1.75 * 2^8.
static inline uchar mxfp8_ue8m0_from_amax(float amax) {
  if (!(amax > 0.0f)) return (uchar)127;
  const uint bits = as_uint(amax);
  const int biased = (int)(bits >> 23) - 8 + ((bits & 0x7fffffu) > 0x600000u);
  return (uchar)clamp(biased, 1, 254);
}

// Saturate and round to nearest even. Subnormal E4M3FN codes count units of 2^-9.
static inline uchar f32_to_e4m3fn(float x, uchar scale) {
  const uint sign = (as_uint(x) >> 24) & 128u;
  const float mag = fabs(x) * as_float((254u - (uint)scale) << 23);
  if (mag >= 448.0f) return (uchar)(sign | 126u);
  if (!(mag > 0.0f)) return (uchar)sign;
  if (mag < 0x1p-6f) return (uchar)(sign | convert_uint_rte(mag * 512.0f));
  const uint bits = as_uint(mag) - (120u << 23);
  const uint rounded = (bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20;
  return (uchar)(sign | rounded);
}

#endif
