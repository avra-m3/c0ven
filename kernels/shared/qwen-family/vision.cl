// The Qwen encoder steps between BF16 products. See docs/spec/MODEL_VISION.md, sections 2 and 3.
#include "qwen-family/vision.h"

__kernel void v_embed(__global const uchar *pix, uint n, uint first, uint gh, uint gw, uint frames,
                      __global const float *wt, __global const float *bias, __global const float *pos_tab,
                      __global float *x, uint width, uint patch, uint grid, uint merge) {
  __local float tile[V_EMB_PATCHES * V_EMB_WI];
  vision_embed(pix, n, first, gh, gw, frames, wt, bias, pos_tab, x, width, patch, grid, merge, tile);
}

REQD_SG __kernel void v_norm(__global const float *x, uint n, __global const float *g, __global const float *b,
                             __global ushort *out, uint width, float eps) {
  const uint t = get_group_id(0);
  if (t >= n) return;
  vit_norm_row(x + (ulong)t * width, width, eps, g, b, out + (ulong)t * width, (__global float *)0);
}

__kernel void v_qkv(__global const float *y, __global const float *bias, uint n, uint first, uint gw,
                    __global half *q, __global half *k, __global half *v, uint width, uint hd, uint merge) {
  vision_qkv(y, bias, n, first, gw, q, k, v, width, hd, merge);
}

// ggml's GELU on the CPU (section 3.4): 0 at or below -10, x at or above 10, else the table's value at x rounded to
// fp16. The host fills the table as ggml does, with glibc's tanhf: the card's tanh differs by a few ulps, and for
// negative x the sum 1 + tanh cancels enough for that to change the fp16 result.
static inline float gelu_ref(float x, __global const half *table) {
  if (x <= -10.0f) return 0.0f;
  if (x >= 10.0f) return x;
  return vload_half(as_ushort(convert_half_rte(x)), table);
}

// out[t][i] = bf16(GELU(y[t][i] + b[i])), i < cols, t < n; rows ldy and ldo values apart, out zero from cols to ldo.
// table is the GELU's 65,536 fp16 values, by the bits of x as fp16. One work-item per value of out: global (ldo, n).
__kernel void v_bias_gelu(__global const float *y, uint ldy, __global const float *b, uint cols, uint n,
                          __global ushort *out, uint ldo, __global const half *table) {
  const uint i = get_global_id(0), t = get_global_id(1);
  if (i >= ldo || t >= n) return;
  out[(ulong)t * ldo + i] = i < cols ? f32_to_bf16(gelu_ref(y[(ulong)t * ldy + i] + b[i], table)) : 0;
}

// x[t][i] += y[t][i] + b[i], i < width, t < n.
__kernel void v_residual(__global float *x, __global const float *y, __global const float *b, uint n, uint width) {
  const uint i = get_global_id(0), t = get_global_id(1);
  if (i >= width || t >= n) return;
  x[(ulong)t * width + i] += y[(ulong)t * width + i] + b[i];
}

// out[t][i] = y[t][i] + b[i], i < cols, t < n; rows cols values apart. Global (cols, n).
__kernel void v_bias(__global const float *y, __global const float *b, uint cols, uint n, __global float *out) {
  const uint i = get_global_id(0), t = get_global_id(1);
  if (i >= cols || t >= n) return;
  out[(ulong)t * cols + i] = y[(ulong)t * cols + i] + b[i];
}
