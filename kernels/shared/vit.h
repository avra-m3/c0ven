// Shared ViT merge coordinates, LayerNorm, and XMX attention.
// VIT_ATTN_TILES selects how many 16-value output tiles one group computes.
#ifndef KERNELS_SHARED_VIT_H
#define KERNELS_SHARED_VIT_H

#include "builtins.h"

// Patch (row, column) in row-major windows of row-major patches.
static inline uint2 vit_patch_rc(uint n, uint gw, uint merge) {
  const uint win = n / (merge * merge), r = win / (gw / merge), c = win % (gw / merge);
  return (uint2)(merge * r + n / merge % merge, merge * c + n % merge);
}

// Single-sub-group LayerNorm of one row of D floats: writes bf16 to out_bf16 and/or f32 to out_f32 when non-null.
static inline void vit_norm_row(__global const float *xr, uint D, float eps, __global const float *g,
                                __global const float *b, __global ushort *out_bf16, __global float *out_f32) {
  const uint lane = sg_lane();
  float s = 0.0f;
  for (uint i = lane; i < D; i += SG_SIZE) s += xr[i];
  const float mean = sg_sum(s) / (float)D;
  float v = 0.0f;
  for (uint i = lane; i < D; i += SG_SIZE) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  const float inv = 1.0f / sqrt(sg_sum(v) / (float)D + eps);
  for (uint i = lane; i < D; i += SG_SIZE) {
    const float y = (xr[i] - mean) * inv * g[i] + b[i];
    if (out_bf16) out_bf16[i] = f32_to_bf16(y);
    if (out_f32) out_f32[i] = y;
  }
}

#ifdef VIT_ATTN_TILES
// Unmasked attention. Queries and keys use heads padded to 16 values. Each output tile reads the full head.
// Groups (heads, ceil(nq / 16), ceil(hd / (16 * VIT_ATTN_TILES))), local 16; output is unpadded BF16.
static inline void vit_attn_xmx(__global const half *q, uint nq, __global const half *k, __global const half *v,
                                uint npos, float scale, __global ushort *o, uint hd) {
  const uint h = get_group_id(0), t0 = 16u * get_group_id(1), lane = sg_lane();
  if (t0 >= nq) return;
  const uint heads = get_num_groups(0), tiles = (hd + 15) / 16;
  const uint first = get_group_id(2) * VIT_ATTN_TILES, count = min(tiles - first, (uint)VIT_ATTN_TILES);
  const uint pitch = heads * tiles * 32, x0 = h * tiles * 16;
  int8 qb[VIT_ATTN_TILES];
  for (uint d = 0; d < min(tiles, (uint)VIT_ATTN_TILES); d++)
    qb[d] = sg_load_16b_t16x16(q, pitch, nq, pitch, x0 + 16 * d, t0);
  float8 ae[VIT_ATTN_TILES], ao[VIT_ATTN_TILES];
  for (uint j = 0; j < count; j++) ae[j] = ao[j] = (float8)0.0f;
  float mrow = -INFINITY, lrow = 0.0f;
  for (uint key0 = 0; key0 < npos; key0 += 16u) {
    float8 s0 = (float8)0.0f, s1 = (float8)0.0f;
    for (uint d = 0; d < tiles; d++) {
      const uint x = x0 + 16 * d;
      const int8 b = d < VIT_ATTN_TILES ? qb[d] : sg_load_16b_t16x16(q, pitch, nq, pitch, x, t0);
      s0 = dpas_f16(sg_load_16b_8x16(k, pitch, npos, pitch, x, key0), b, s0);
      s1 = dpas_f16(sg_load_16b_8x16(k, pitch, npos, pitch, x, key0 + 8), b, s1);
    }
    s0 *= scale;
    s1 *= scale;
    if (key0 + 16u > npos) {
      float sm[16];
      vstore8(s0, 0, sm);
      vstore8(s1, 1, sm);
      for (uint m = 0; m < 16u; m++)
        if (key0 + m >= npos) sm[m] = -INFINITY;
      s0 = vload8(0, sm);
      s1 = vload8(1, sm);
    }
    const float8 mx8 = fmax(s0, s1);
    const float4 mx4 = fmax(mx8.lo, mx8.hi);
    const float mn = fmax(mrow, fmax(fmax(mx4.x, mx4.y), fmax(mx4.z, mx4.w)));
    const float alpha = exp(mrow - mn);
    const float8 p0 = exp(s0 - mn), p1 = exp(s1 - mn);
    const float8 ps = p0 + p1;
    const float4 ps4 = ps.lo + ps.hi;
    lrow = lrow * alpha + (ps4.x + ps4.y + ps4.z + ps4.w);
    mrow = mn;
    const half8 h0 = convert_half8(p0), h1 = convert_half8(p1);
    const int8 pb = as_int8((half16)(h0, h1));
    for (uint j = 0; j < count; j++) {
      const uint8 w = as_uint8(sg_load_16b_t16x16(v, pitch, npos, pitch, x0 + 16 * (j + first), key0));
      ae[j] = dpas_f16(as_short8(convert_ushort8(w & 0xffffu)), pb, ae[j] * alpha);
      ao[j] = dpas_f16(as_short8(convert_ushort8(w >> 16)), pb, ao[j] * alpha);
    }
  }
  const uint t = t0 + lane;
  if (t >= nq) return;
  const float inv = 1.0f / lrow;
  __global uint *row = (__global uint *)(o + (ulong)t * heads * hd + h * hd + 16 * first);
  for (uint j = 0; j < count; j++) {
    float e[8], d[8];
    vstore8(ae[j] * inv, 0, e);
    vstore8(ao[j] * inv, 0, d);
    for (uint m = 0; m < 8u; m++)
      if (16u * (j + first) + 2u * m < hd) row[8u * j + m] = (uint)f32_to_bf16(e[m]) | ((uint)f32_to_bf16(d[m]) << 16);
  }
}
#endif

#endif
