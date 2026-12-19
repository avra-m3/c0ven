// Sparse-attention indexer helpers shared by model kernels.
// The includer defines INDEX_HEADS (query heads) and INDEX_DIM (head width) before including this header.
#ifndef KERNELS_SHARED_INDEXER_H
#define KERNELS_SHARED_INDEXER_H

#include "builtins.h"

#ifndef INDEX_HEADS
#error "define INDEX_HEADS before including kernels/shared/indexer.h"
#endif
#ifndef INDEX_DIM
#error "define INDEX_DIM before including kernels/shared/indexer.h"
#endif

// This card's blocks complete at a row's position: b < nb with b % C == c, local indices 0 .. own - 1.
static inline uint idx_own(uint nb, uint c, uint C) { return nb > c ? (nb - c + C - 1) / C : 0; }

// How many of the n increasing blocks in l are below b.
static inline uint idx_below(__local const uint *l, uint n, uint b) {
  uint lo = 0, hi = n;
  while (lo < hi) {
    uint mid = (lo + hi) / 2;
    if (l[mid] < b) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// One pooled block's score: sum_h relu(q_h . K). The heads share the key.
static inline float index_score(__global const float *q, __global const float *key) {
  float score = 0.0f;
  for (uint h = 0; h < INDEX_HEADS; h++) {
    float dot = 0.0f;
    for (uint i = 0; i < INDEX_DIM; i++) dot += q[h * INDEX_DIM + i] * key[i];
    score += fmax(dot, 0.0f);
  }
  return score;
}

#endif
