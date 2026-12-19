// Hyper-connection arithmetic shared by model kernels. A row is [HC_STREAMS][width].
// The includer defines HC_STREAMS (streams per row) and HC_MEAN (their mean, the down/inject scale).
#ifndef KERNELS_SHARED_HC_H
#define KERNELS_SHARED_HC_H

#include "builtins.h"
#include "math.h"

#ifndef HC_STREAMS
#error "define HC_STREAMS before including kernels/shared/hc.h"
#endif
#ifndef HC_MEAN
#error "define HC_MEAN before including kernels/shared/hc.h"
#endif

// Position of column i in a residual row: each stream repeats the width's values.
__attribute__((always_inline)) static inline ulong hc_source(uint row, uint width, uint i) {
  return (ulong)row * width + i % width;
}

// RMSNorm scale of a stream, from its sum of squares posted through the work-group reduction.
__attribute__((always_inline)) static inline float hc_rms(float ss, uint width, float eps, __local float *red) {
  return rsqrt(wg_sum(ss, red) / (float)width + eps);
}

__attribute__((always_inline)) static inline float hc_gate(float x) { return 1.0f / (1.0f + exp(-x)); }

// The mix's value for one column: the streams' mean of n_s * sigmoid(a_s). n is [HC_STREAMS][width] and a is
// value-major [width][HC_STREAMS] at the row.
__attribute__((always_inline)) static inline float hc_read(uint row, uint width, uint row_stride, uint i,
                                                           __global const float *n, __global const float *a) {
  float acc = 0.0f;
  for (uint s = 0; s < HC_STREAMS; s++)
    acc += n[(ulong)row * row_stride + s * width + i] * hc_gate(a[(ulong)row * row_stride + i * HC_STREAMS + s]);
  return acc * HC_MEAN;
}

// A stream's gain from its inject logit, and the residual update with that gain.
__attribute__((always_inline)) static inline float hc_gain(float logit) { return 2.0f * hc_gate(logit * HC_MEAN); }
__attribute__((always_inline)) static inline float hc_update(float x, float y, float gain) { return x + gain * y; }

#endif
