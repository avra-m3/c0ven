// Static BF16 hyper-connection helpers built on kernels/shared/hc.h (HC_MEAN=1 for static writer gain).
#pragma once
#ifndef HC_STREAMS
#define HC_STREAMS 1
#endif
#ifndef HC_MEAN
#define HC_MEAN 1.0f
#endif
#include "hc.h"

// Static weights and residuals round at BF16 tensor boundaries.
static inline float hc_round(float x) { return bf16_to_f32(f32_to_bf16(x)); }

static inline float hc_update_bf16(float x, float y, float gain, __global const ushort *retention, float max_forget,
                                   uint s) {
  if (retention) {
    float keep = hc_round(1.0f - max_forget * hc_gate(-bf16_to_f32(retention[s])));
    x = hc_round(x * keep);
    gain = hc_round(gain);
  }
  return x + gain * y;
}
