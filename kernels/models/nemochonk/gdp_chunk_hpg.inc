// SIMD8 WY products. A chunk holds 64 updates, so a token can straddle two chunks.
#include "xmx.h"

// One 8 by 8 tile of Q K^T or K K^T. Both operands have the packed step stride.
static inline float8 gdp_dot(__global const half *a, __global const half *k, uint nch, uint len, uint i, uint j) {
  float8 sum = (float8)0;
  for (uint d = 0; d < GDN_K; d += 16) {
    xmx_a_t left = xmx_load_a8((__global const ushort *)a, nch, len, d, i);
    int8 right = xmx_load_b((__global const ushort *)k, GDN_K, len, nch, d, j);
    sum = xmx_dpas_f16(left, right, sum);
  }
  return sum;
}

// Decay from just after update j through update i. Multiplying avoids division by a vanishing prefix.
static inline float gdp_decay(__local const float *decay, uint j, uint i) {
  float p = 1;
  for (uint t = j + 1; t <= i; ++t) p *= decay[t];
  return p;
}

REQD_XMX_SG __kernel void p_gdp_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nvh,
                                        uint total_steps, __global half *w16, __global half *u_wy, ulong wu_stride,
                                        __global half *kt16, __global float *gam, uint max_chunks) {
  const uint h = get_group_id(0), chunk = get_group_id(1), first = chunk * GDN_CHUNK;
  if (first >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - first), lid = get_local_id(0);
  const ulong idx = (ulong)h * max_chunks + chunk;
  __global const half *keys = u16 + (ulong)first * nch + (nvh + h) * GDN_K;
  __global const half *values = u16 + (ulong)first * nch + 2 * nvh * GDN_K + h * GDN_V;
  __global half *kt = kt16 + idx * GDN_K * GDN_CHUNK;
  __global float *g = gam + idx * 2 * GDN_CHUNK;
  __local float decay[GDN_CHUNK], beta[GDN_CHUNK], prefix[GDN_CHUNK];
  __local float lower[GDN_CHUNK][GDN_CHUNK];
  if (lid < len) {
    decay[lid] = exp(gb[(ulong)(first + lid) * 2 * nvh + h]);
    beta[lid] = gb[(ulong)(first + lid) * 2 * nvh + nvh + h];
  }
  for (uint t = 0; t < GDN_CHUNK; ++t)
    kt[lid * GDN_CHUNK + t] = t < len ? keys[t * nch + lid] : 0.0h;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < GDN_CHUNK) {
    prefix[lid] = lid < len ? decay[0] * gdp_decay(decay, 0, lid) : 0;
    g[lid] = prefix[lid];
    g[GDN_CHUNK + lid] = lid < len ? gdp_decay(decay, lid, len - 1) : 0;
  }
  for (uint tile = sg_id(); tile < 64; tile += get_num_sub_groups()) {
    const uint i = 8 * (tile / 8), j = 8 * (tile % 8);
    if (i >= len || j > i) continue;
    const float8 dots = gdp_dot(keys, keys, nch, len, i, j);
    const uint col = j + sg_lane();
    for (uint m = 0; m < 8 && i + m < len; ++m)
      if (col < i + m) lower[i + m][col] = dots[m] * beta[i + m] * gdp_decay(decay, col, i + m);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Solve (I + lower) [W | U] = beta [prefix K | V] one column per work-item.
  // Forward substitution keeps the solve in FP32 without Xe2's TF32 inverse.
  for (uint c = lid; c < GDN_K + GDN_V; c += GDN_K) {
    const bool key = c < GDN_K;
    const uint d = key ? c : c - GDN_K, width = key ? GDN_K : GDN_V;
    __global const half *src = key ? keys : values;
    __global half *dst = (key ? w16 : u_wy) + ((ulong)h * wu_stride + first) * width;
    float solved[GDN_CHUNK];
    for (uint i = 0; i < len; ++i) {
      float x = beta[i] * (key ? prefix[i] : 1.f) * src[i * nch + d];
      for (uint j = 0; j < i; ++j) x -= lower[i][j] * solved[j];
      solved[i] = x;
      dst[i * width + d] = convert_half(x);
    }
  }
}

// Four SIMD8 sub-groups own 32 complete value columns of S across all chunks.
REQD_XMX_SG __kernel void p_gdp_state_recur(__global const half *u16, uint nch, __global const half *w16,
                                            __global half *u_wy, ulong wu_stride, __global float *S, uint nvh,
                                            uint total_steps, __global half *raw16, __global const half *kt16,
                                            __global const float *gam, uint max_chunks) {
  const uint h = get_group_id(0), c = get_group_id(1) * 32 + get_local_id(0);
  __global float *state = S + ((ulong)h * GDN_V + c) * GDN_K;
  float8 s[GDN_K / 8];
  for (uint i = 0; i < GDN_K / 8; ++i) s[i] = vload8(i, state);
  for (uint first = 0; first < total_steps; first += GDN_CHUNK) {
    const uint len = min((uint)GDN_CHUNK, total_steps - first);
    const ulong idx = (ulong)h * max_chunks + first / GDN_CHUNK;
    __global const float *g = gam + idx * 2 * GDN_CHUNK;
    __global const ushort *kt = (__global const ushort *)kt16 + idx * GDN_K * GDN_CHUNK;
    __global const ushort *q = (__global const ushort *)u16 + (ulong)first * nch + h * GDN_K;
    __global const ushort *w = (__global const ushort *)w16 + ((ulong)h * wu_stride + first) * GDN_K;
    __global half *u = u_wy + ((ulong)h * wu_stride + first) * GDN_V + c;
    __global half *raw = raw16 + ((ulong)first * nvh + h) * GDN_V + c;
    for (uint i = 0; i < len; i += 8) {
      float8 ws = (float8)0, qs = (float8)0;
      for (uint d = 0; d < GDN_K; d += 16) {
        int8 b = as_int8(convert_half16((float16)(s[d / 8], s[d / 8 + 1])));
        ws = xmx_dpas_f16(xmx_load_a8(w, GDN_K, len, d, i), b, ws);
        qs = xmx_dpas_f16(xmx_load_a8(q, nch, len, d, i), b, qs);
      }
      for (uint m = 0; m < 8 && i + m < len; ++m) {
        u[(i + m) * GDN_V] = convert_half((float)u[(i + m) * GDN_V] - ws[m]);
        raw[(i + m) * nvh * GDN_V] = convert_half(g[i + m] * qs[m]);
      }
    }
    for (uint d = 0; d < GDN_K / 8; ++d) s[d] *= g[len - 1];
    for (uint i = 0; i < len; i += 16) {
      half16 delta = (half16)0;
      for (uint m = 0; m < 16 && i + m < len; ++m)
        delta[m] = convert_half(g[GDN_CHUNK + i + m] * u[(i + m) * GDN_V]);
      for (uint d = 0; d < GDN_K / 8; ++d) {
        xmx_a_t a = xmx_load_a8(kt, GDN_CHUNK, GDN_K, i, d * 8);
        s[d] = xmx_dpas_f16_first(a, as_int8(delta), s[d]);
      }
    }
  }
  for (uint i = 0; i < GDN_K / 8; ++i) vstore8(s[i], i, state);
}

// Add the causal, within-chunk read to the incoming state's contribution. Only update three emits a token.
REQD_XMX_SG __kernel void p_gdp_intra_raw(__global const half *u16, uint nch, __global const float *gb,
                                          __global const half *u_wy, ulong wu_stride, uint nvh, uint total_steps,
                                          __global const half *raw16, __global float *raw) {
  const uint first = get_group_id(1) * GDN_CHUNK, h = get_group_id(0);
  if (first >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - first), lid = get_local_id(0);
  __local float decay[GDN_CHUNK];
  if (lid < len) decay[lid] = exp(gb[(ulong)(first + lid) * 2 * nvh + h]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint i = 8 * sg_id();
  if (i >= len) return;
  __global const half *q = u16 + (ulong)first * nch + h * GDN_K;
  __global const half *u = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
  float8 o[GDN_V / 8];
  for (uint d = 0; d < GDN_V / 8; ++d) o[d] = (float8)0;
  for (uint j = 0; j <= i; j += 16) {
    ushort8 score[2];
    for (uint b = 0; b < 2; ++b) {
      const uint col = j + 8 * b + sg_lane();
      float8 dots = gdp_dot(q, q + nvh * GDN_K, nch, len, i, j + 8 * b);
      for (uint m = 0; m < 8; ++m)
        dots[m] = i + m < len && col <= i + m ? dots[m] * gdp_decay(decay, col, i + m) : 0;
      score[b] = as_ushort8(convert_half8(dots));
    }
    xmx_a_t a = xmx_attention_p(score[0], score[1]);
    for (uint d = 0; d < GDN_V / 8; ++d) {
      half16 delta = (half16)0;
      for (uint m = 0; m < 16 && j + m < len; ++m) delta[m] = u[(j + m) * GDN_V + d * 8 + sg_lane()];
      o[d] = xmx_dpas_f16_first(a, as_int8(delta), o[d]);
    }
  }
  for (uint m = 0; m < 8 && i + m < len; ++m) {
    const uint step = first + i + m;
    if (step % GDN_U != GDN_U - 1) continue;
    for (uint d = 0; d < GDN_V / 8; ++d) {
      const uint c = d * 8 + sg_lane();
      const float inter = raw16[((ulong)step * nvh + h) * GDN_V + c];
      raw[((ulong)(step / GDN_U) * nvh + h) * GDN_V + c] = (inter + o[d][m]) * rsqrt((float)GDN_K);
    }
  }
}
