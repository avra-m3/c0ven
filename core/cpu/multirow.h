// Decode a row to floats or reuse its codes in several dot products (multirow.cpp).
#pragma once

#include <cstdint>
#include <span>

#include "util/parallel.h"

namespace engine {

// Expand n values from whole blocks into n floats. The bits match ggml's to_float.
using RowDecoder = void (*)(const void *src, float *out, int64_t n);

// Uses the CPU's packed decoder where available, otherwise the ggml type's to_float (possibly null).
RowDecoder row_decoder_for(uint32_t type);

// Decode equal-width rows into adjacent floats. Each worker owns a contiguous slice of out.
inline void decode_rows(Pool &pool, uint32_t type, std::span<const uint8_t *const> rows, uint64_t width, float *out) {
  if (rows.empty() || !width) return;
  // A pool sized for concurrent file reads can dwarf the work of unpacking its rows.
  constexpr uint64_t values = (128 << 10) / sizeof(float);
  const uint64_t groups = 1 + (rows.size() * width - 1) / values;
  const auto decode = row_decoder_for(type);
  auto chunk = [&](uint64_t i) {
    const auto end = rows.size() * (i + 1) / groups;
    for (size_t j = rows.size() * i / groups; j < end; ++j) decode(rows[j], out + j * width, width);
  };
  if (groups == 1) chunk(0);
  else pool.run(groups, chunk);
}

// s[r] = dot(x, y[r]) for r < R: x is one row of n values of the weight type, each y[r] a row in the type's
// vec_dot_type (q8_K, or q8_0 for IQ4_NL and Q2_0). The bits equal ggml's vec_dot row by row.
using DotRows = void (*)(int n, const void *x, const void *const *y, int R, float *s);

// IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL and Q2_0 require an AVX2 ggml build and AVX2, FMA and F16C on the host.
// Otherwise returns null; the caller then dots each row with ggml.
DotRows dot_rows_for(uint32_t type);

}  // namespace engine
