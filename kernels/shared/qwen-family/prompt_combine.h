// Qwen prompt exchange for groups of 512 channels, 64 threads.
#ifndef KERNELS_SHARED_QWEN_FAMILY_PROMPT_COMBINE_H
#define KERNELS_SHARED_QWEN_FAMILY_PROMPT_COMBINE_H

// Accumulate routed outputs in rank order before the gated shared expert.
// Local and peer buffers may need different row ranges. Block stores keep peer writes contiguous.
REQD_SG __kernel void p_moe_combine(__global const half *y, __global const uint *inv, __global const float *w,
                                    __global const float *s, __global const float *rl, __global const PromptPlan *pp,
                                    __global half *out, __global half *out2, uint r0, uint r1, uint y2_r0,
                                    uint y2_r1, uint experts) {
  const uint t = get_group_id(1);
  ROW_OR_RETURN(t)
  const bool w_out = t >= r0 && t < r1;
  const bool w_out2 = out2 && t >= y2_r0 && t < y2_r1;
  if (!w_out && !w_out2) return;
  const uint at = (get_group_id(0) * 4 + sg_id()) * 128;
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
  const ushort8 ov = (ushort8)(as_ushort(convert_half(a0)), as_ushort(convert_half(a1)), as_ushort(convert_half(a2)),
                               as_ushort(convert_half(a3)), as_ushort(convert_half(a4)), as_ushort(convert_half(a5)),
                               as_ushort(convert_half(a6)), as_ushort(convert_half(a7)));
  const ulong dst = (ulong)t * Q_EMBD + at;
  if (w_out) sg_write_us8((__global ushort *)out + dst, ov);
  if (w_out2) sg_write_us8((__global ushort *)out2 + dst, ov);
}

#endif
