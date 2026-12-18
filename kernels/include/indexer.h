// One score per candidate: a pooled block or a single token. The four heads share a key.
#pragma once
#include "topk.h"

#ifdef INDEX_BF16
typedef ushort index_operand;
#define INDEX_LOAD(x) bf16_to_f32(x)
#else
typedef float index_operand;
#define INDEX_LOAD(x) (x)
#endif

static inline float index_score(__global const index_operand *q, __global const index_operand *key,
                                __global const ushort *weights) {
  float score = 0.f;
  for (uint h = 0; h < 4; h++) {
    float dot = 0.f;
    for (uint i = 0; i < 128; i++) dot += INDEX_LOAD(q[h * 128 + i]) * INDEX_LOAD(key[i]);
    if (weights)
      score += (bf16_to_f32(weights[h]) * .5f) * fmax(dot * 0.08838834764831845f, 0.f);
    else
      score += fmax(dot, 0.f);
  }
  return score;
}

// The two lists contain disjoint, increasing logical IDs. Inserting each ID at its
// rank across both lists preserves topk_select's tie break even across card boundaries.
static inline void index_insert(__global const uint *ids, __global const float *values, uint n,
                                __global const uint *other, uint m, __local uint *merged_ids,
                                __global float *merged) {
  for (uint i = get_local_id(0); i < n; i += TOPK_WG) {
    uint id = ids[i], lo = 0, hi = m;
    while (lo < hi) {
      uint mid = (lo + hi) / 2;
      if (other[mid] < id) lo = mid + 1; else hi = mid;
    }
    merged_ids[i + lo] = id;
    merged[i + lo] = values[i];
  }
}

// Scores are in logical order. Merged lists need a second lookup from rank to block or token.
static inline void index_merge(__global const float *scores, uint total, uint want, __local const uint *ids,
                               __global uint *out, __global float *best, __local uint *hist, __local uint *scan) {
  topk_select(scores, total, want, out, best, hist, scan);
  if (ids) {
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (uint i = get_local_id(0); i < want; i += TOPK_WG) out[i] = ids[out[i]];
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
}
