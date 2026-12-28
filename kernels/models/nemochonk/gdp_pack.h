// Chunked FP16 XMX WY-transform Gated Delta Product (K=128, V=64, U=3) prompt kernels.
// Unrolls T tokens with U=3 updates/token into 3*T standard GDN steps:
//   step 3*t + 0: (q=0,   k=k_{t,0}, v=v_{t,0}, g=g_t, beta=beta_{t,0})
//   step 3*t + 1: (q=0,   k=k_{t,1}, v=v_{t,1}, g=0,   beta=beta_{t,1})
//   step 3*t + 2: (q=q_t, k=k_{t,2}, v=v_{t,2}, g=0,   beta=beta_{t,2}) -> raw[t]
#define GDN_K 128
#define GDN_V 64
#define GDN_U 3
#define GDN_CHUNK 64
#define GDN_PARTS 4

#include "builtins.h"
#include "gdn.h"
#include "nano_hc.h"
#include "step.h"

// Fused 64-token sliding-window conv1d + SiLU + Q/K L2 norm -> direct FP16 WY u16 + gb3.
// Grid: (src_nch / 128, ceil(rows / 64), 1), local: 64 (4 sub-groups x 16 lanes, 2 channels/lane).
REQD_SG __kernel void p_gdp_conv_pack_wy(__global const ushort *x, __global const ushort *qw,
                                         __global const ushort *kw, __global const ushort *vw,
                                         __global const ushort *history, __global const float *gb,
                                         uint nvh, uint rows, __global half *u16, __global float *gb3) {
  __local float red[4];
  const uint g = get_group_id(0), lid = get_local_id(0), sg = sg_id(), lane = sg_lane();
  const uint c0 = g * 128 + lid * 2;
  const uint t0 = get_group_id(1) * 64;
  if (t0 >= rows) return;
  const uint len = min(64u, rows - t0);
  const uint q_width = nvh * GDN_K;
  const uint end_k = (1 + GDN_U) * q_width;
  const uint channels = get_num_groups(0) * 128;
  const uint dst_nch = nvh * (2 * GDN_K + GDN_V);
  __global const ushort *w0p = c0 < q_width ? qw + c0 * 4 :
                               c0 < end_k ? kw + (c0 - q_width) * 4 : vw + (c0 - end_k) * 4;
  __global const ushort *w1p = w0p + 4;
  const float4 t_0 = (float4)(bf16_to_f32(w0p[0]), bf16_to_f32(w0p[1]), bf16_to_f32(w0p[2]), bf16_to_f32(w0p[3]));
  const float4 t_1 = (float4)(bf16_to_f32(w1p[0]), bf16_to_f32(w1p[1]), bf16_to_f32(w1p[2]), bf16_to_f32(w1p[3]));
#define LOAD_X2(r)                                                                                    \
  ((r) < 0 ? vload2(0, history + (ulong)(uint)((r) + 3) * channels + c0)                              \
           : vload2(0, x + (ulong)(r) * channels + c0))
  ushort2 h0 = LOAD_X2((int)t0 - 3), h1 = LOAD_X2((int)t0 - 2), h2 = LOAD_X2((int)t0 - 1);
  float2 v0 = (float2)(bf16_to_f32(h0.s0), bf16_to_f32(h0.s1));
  float2 v1 = (float2)(bf16_to_f32(h1.s0), bf16_to_f32(h1.s1));
  float2 v2 = (float2)(bf16_to_f32(h2.s0), bf16_to_f32(h2.s1));
#undef LOAD_X2
  for (uint dt = 0; dt < len; dt++) {
    const uint t = t0 + dt;
    ushort2 h3 = vload2(0, x + (ulong)t * channels + c0);
    float2 v3 = (float2)(bf16_to_f32(h3.s0), bf16_to_f32(h3.s1));
    float a0 = hc_round(gdn_conv4(t_0, (float4)(v0.s0, v1.s0, v2.s0, v3.s0)));
    float a1 = hc_round(gdn_conv4(t_1, (float4)(v0.s1, v1.s1, v2.s1, v3.s1)));
    float u0 = hc_round(a0 / (1.0f + exp(-a0)));
    float u1 = hc_round(a1 / (1.0f + exp(-a1)));
    if (c0 < end_k) {
      float s = sub_group_reduce_add(u0 * u0 + u1 * u1);
      if (lane == 0) red[sg] = s;
      barrier(CLK_LOCAL_MEM_FENCE);
      float inv = rsqrt((red[0] + red[1]) + (red[2] + red[3]) + 1e-6f);
      barrier(CLK_LOCAL_MEM_FENCE);  // All four subgroups must finish reading before the next token posts.
      u0 *= inv;
      u1 *= inv;
    }
    const half2 vh = (half2)(convert_half(u0), convert_half(u1));
    if (g < nvh) {
      const ulong step0 = (ulong)t * GDN_U;
      vstore2((half2)(0.0h, 0.0h), 0, u16 + (step0 + 0) * dst_nch + g * GDN_K + lid * 2);
      vstore2((half2)(0.0h, 0.0h), 0, u16 + (step0 + 1) * dst_nch + g * GDN_K + lid * 2);
      vstore2(vh, 0, u16 + (step0 + 2) * dst_nch + g * GDN_K + lid * 2);
      if (lid == 0) {
        __global const float *gr = gb + (ulong)t * (1 + GDN_U) * nvh;
        for (uint s = 0; s < GDN_U; s++) {
          gb3[(step0 + s) * 2 * nvh + g] = (s == 0) ? gr[g] : 0.0f;
          gb3[(step0 + s) * 2 * nvh + nvh + g] = gr[nvh + g * GDN_U + s];
        }
      }
    } else if (c0 < end_k) {
      const uint idx = g - nvh;
      const uint hh = idx / GDN_U, s = idx % GDN_U;
      vstore2(vh, 0, u16 + ((ulong)t * GDN_U + s) * dst_nch + (nvh + hh) * GDN_K + lid * 2);
    } else {
      const uint c_v = c0 - end_k;
      const uint v_idx = c_v / GDN_V, d = c_v % GDN_V;
      const uint hh = v_idx / GDN_U, s = v_idx % GDN_U;
      vstore2(vh, 0, u16 + ((ulong)t * GDN_U + s) * dst_nch + 2 * nvh * GDN_K + hh * GDN_V + d);
    }
    v0 = v1; v1 = v2; v2 = v3;
  }
}

// Grid: (nvh, rows, 1), local: 128.
// Packs Nano's FP32 u [rows, nvh*(128 + 3*128 + 3*64)] and gb [rows, 4*nvh] into
// 3*rows standard GDN steps: u16 [3*rows, nvh*(128+128+64)] and gb3 [3*rows, 2*nvh].
__kernel void p_gdp_pack_wy(__global const float *u, uint src_nch, __global const float *gb,
                            uint nvh, __global half *u16, __global float *gb3) {
  const uint h = get_group_id(0), t = get_group_id(1), d = get_local_id(0);
  const uint dst_nch = nvh * (2 * GDN_K + GDN_V);
  __global const float *ur = u + (ulong)t * src_nch;
  __global const float *gr = gb + (ulong)t * (1 + GDN_U) * nvh;
  const float qv = ur[h * GDN_K + d];
  for (uint s = 0; s < GDN_U; s++) {
    const ulong step = (ulong)t * GDN_U + s;
    __global half *dst = u16 + step * dst_nch;
    dst[h * GDN_K + d] = (s == GDN_U - 1) ? convert_half(qv) : (half)0.0h;
    dst[(nvh + h) * GDN_K + d] = convert_half(ur[(nvh + h * GDN_U + s) * GDN_K + d]);
    if (d < GDN_V) {
      dst[2 * nvh * GDN_K + h * GDN_V + d] =
          convert_half(ur[(1 + GDN_U) * nvh * GDN_K + (h * GDN_U + s) * GDN_V + d]);
    }
    if (d == 0) {
      gb3[step * 2 * nvh + h] = (s == 0) ? gr[h] : 0.0f;
      gb3[step * 2 * nvh + nvh + h] = gr[nvh + h * GDN_U + s];
    }
  }
}
