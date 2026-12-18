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

// Scores are in logical order. A merged multi-card list needs a second lookup from rank to block;
// a replicated token index already has the final cell numbers.
static inline void index_merge(__global const float *scores, uint total, uint want, __local const uint *ids,
                               __global uint *out, __global float *best, __local uint *hist, __local uint *scan) {
  topk_select(scores, total, want, out, best, hist, scan);
  if (ids) {
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (uint i = get_local_id(0); i < want; i += TOPK_WG) out[i] = ids[out[i]];
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
}
