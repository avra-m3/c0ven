// One sub-group combines 128 channels in routing order, then adds the gated shared expert.
#ifndef KERNELS_SHARED_QWEN_FAMILY_PROMPT_COMBINE_H
#define KERNELS_SHARED_QWEN_FAMILY_PROMPT_COMBINE_H

#include "builtins.h"
#include "math.h"

static inline ushort8 qwen_prompt_experts(__global const half *y, __global const uint *inv, __global const float *w,
                                          __global const float *s, __global const float *rl, uint t, uint at,
                                          uint experts) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint k = 0; k < Q_USED; k++) {
    const float wk = w[t * Q_USED + k];
    const ulong row = inv[t * Q_USED + k];
    const ushort8 yv = sg_read_us8((__global const ushort *)(y + row * Q_EMBD) + at);
    a0 += wk * (float)as_half(yv.s0);
    a1 += wk * (float)as_half(yv.s1);
    a2 += wk * (float)as_half(yv.s2);
    a3 += wk * (float)as_half(yv.s3);
    a4 += wk * (float)as_half(yv.s4);
    a5 += wk * (float)as_half(yv.s5);
    a6 += wk * (float)as_half(yv.s6);
    a7 += wk * (float)as_half(yv.s7);
  }
  const float g = sigmoid(rl[(ulong)t * (experts + 1) + experts]);
  const float8 sv = sg_read_f32_8(s + (ulong)t * Q_EMBD + at);
  a0 += g * sv.s0;
  a1 += g * sv.s1;
  a2 += g * sv.s2;
  a3 += g * sv.s3;
  a4 += g * sv.s4;
  a5 += g * sv.s5;
  a6 += g * sv.s6;
  a7 += g * sv.s7;
  return (ushort8)(as_ushort(convert_half(a0)), as_ushort(convert_half(a1)), as_ushort(convert_half(a2)),
                   as_ushort(convert_half(a3)), as_ushort(convert_half(a4)), as_ushort(convert_half(a5)),
                   as_ushort(convert_half(a6)), as_ushort(convert_half(a7)));
}

#endif
