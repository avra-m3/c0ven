// Chunked FP16 XMX WY-transform Gated Delta Product (K=128, V=64, U=3) prompt kernels for Xe2.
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

#ifndef ENGINE_HPG

#include "qwen-family/gdn_wy.h"

static inline float f8_get(float8 v, uint m) {
  switch (m) {
    case 0: return v.s0;
    case 1: return v.s1;
    case 2: return v.s2;
    case 3: return v.s3;
    case 4: return v.s4;
    case 5: return v.s5;
    case 6: return v.s6;
    default: return v.s7;
  }
}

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

// Grid: (nvh, ceil(3*rows / 64), 1), local: 128 (8 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdp_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nvh,
                                    uint total_steps, __global half *w16, __global half *u_wy, ulong wu_stride,
                                    __global half *kt16, __global float *gam, uint max_chunks) {
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - chunk0);
  const uint first = chunk0;
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float lL[GDN_CHUNK][GDN_CHUNK + 1];
  __local float lTmp[32][33];
  __local float exp_g[GDN_CHUNK], gam_in[GDN_CHUNK], bval[GDN_CHUNK];
  __local ushort lKt[8][16][17];

  if (lid < GDN_CHUNK) {
    if (lid < len) {
      exp_g[lid] = exp(gb[(ulong)(first + lid) * 2 * nvh + h]);
      bval[lid] = gb[(ulong)(first + lid) * 2 * nvh + nvh + h];
    } else {
      exp_g[lid] = 1.0f;
      bval[lid] = 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < GDN_CHUNK) {
    const uint i = lid;
    float p = 1.0f;
    for (int j = (int)i - 1; j >= 0; j--) {
      p *= exp_g[j + 1];
      lL[i][j] = (i < len) ? p : 0.0f;
    }
    lL[i][i] = 1.0f;
    for (uint j = i + 1; j < GDN_CHUNK; j++) lL[i][j] = 0.0f;
    gam_in[i] = (i < len) ? (p * exp_g[0]) : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint chunk_idx = get_group_id(1);
  if (lid < GDN_CHUNK) {
    __global float *g_dst = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    g_dst[lid] = gam_in[lid];
    g_dst[GDN_CHUNK + lid] = (lid < len) ? lL[len - 1][lid] : 0.0f;
  }

  const uint t0 = sg * 8;
  const uint pitch_u = nch * 2, w_k = GDN_K * 2, w_v = GDN_V * 2, kt_p = GDN_CHUNK * 2;
  __global const half *k_base = u16 + (ulong)first * nch + (nvh + h) * GDN_K;

  // Emit chunk-local fp16 K^T[128][64].
  {
    __global half *kt_base = kt16 + ((ulong)h * max_chunks + chunk_idx) * GDN_K * GDN_CHUNK;
    const uint dd = sg * 16;
    for (uint tb = 0; tb < GDN_CHUNK; tb += 16) {
      const ushort8 kr0 = as_ushort8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, (int)dd, (int)tb));
      const ushort8 kr1 = as_ushort8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, (int)dd, (int)(tb + 8)));
      lKt[sg][lane][0] = kr0.s0; lKt[sg][lane][1] = kr0.s1; lKt[sg][lane][2] = kr0.s2; lKt[sg][lane][3] = kr0.s3;
      lKt[sg][lane][4] = kr0.s4; lKt[sg][lane][5] = kr0.s5; lKt[sg][lane][6] = kr0.s6; lKt[sg][lane][7] = kr0.s7;
      lKt[sg][lane][8] = kr1.s0; lKt[sg][lane][9] = kr1.s1; lKt[sg][lane][10] = kr1.s2; lKt[sg][lane][11] = kr1.s3;
      lKt[sg][lane][12] = kr1.s4; lKt[sg][lane][13] = kr1.s5; lKt[sg][lane][14] = kr1.s6; lKt[sg][lane][15] = kr1.s7;
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      ushort out0[8] = {lKt[sg][0][lane], lKt[sg][1][lane], lKt[sg][2][lane], lKt[sg][3][lane],
                        lKt[sg][4][lane], lKt[sg][5][lane], lKt[sg][6][lane], lKt[sg][7][lane]};
      ushort out1[8] = {lKt[sg][8][lane], lKt[sg][9][lane], lKt[sg][10][lane], lKt[sg][11][lane],
                        lKt[sg][12][lane], lKt[sg][13][lane], lKt[sg][14][lane], lKt[sg][15][lane]};
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      sg_store_rows8((__global ushort *)kt_base, kt_p, GDN_K, kt_p, tb, dd + 0, out0);
      sg_store_rows8((__global ushort *)kt_base, kt_p, GDN_K, kt_p, tb, dd + 8, out1);
    }
  }

  // 1. M_kk = tril_strict(K @ K^T) scaled by beta * dec via dpas_f16 (k=16).
  float8 kk0 = (float8)(0.0f), kk1 = (float8)(0.0f), kk2 = (float8)(0.0f), kk3 = (float8)(0.0f);
  if (t0 < len) {
    for (uint dd = 0; dd < GDN_K; dd += 16) {
      const short8 aK = sg_load_16b_8x16(k_base, w_k, len, pitch_u, (int)dd, (int)t0);
      kk0 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 0), kk0);
      if (16 <= t0 + 7) kk1 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 16), kk1);
      if (32 <= t0 + 7) kk2 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 32), kk2);
      if (48 <= t0 + 7) kk3 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 48), kk3);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  #define WRITE_L(cp, acc)                                        \
    if (t0 < len && (cp) * 16 <= t0 + 7) {                        \
      const uint j = (cp) * 16 + lane;                            \
      for (uint m = 0; m < 8; m++) {                              \
        const uint ti = t0 + m;                                   \
        if (ti < len && j < ti && fmax(bval[ti], 0.0f) >= 0.0f) { \
          lL[ti][j] *= bval[ti] * f8_get((acc), m);               \
        } else if (j < ti) {                                      \
          lL[ti][j] = 0.0f;                                       \
        }                                                         \
      }                                                           \
    }
  WRITE_L(0, kk0);
  WRITE_L(1, kk1);
  WRITE_L(2, kk2);
  WRITE_L(3, kk3);
  #undef WRITE_L
  barrier(CLK_LOCAL_MEM_FENCE);

  gdn_wy_invert64(lL, lTmp);

  // 3. W = T_inv @ (beta * gam_in * K) [64x128] and U = T_inv @ (beta * V) [64x64].
  if (t0 < len) {
    __global const half *v_base = u16 + (ulong)first * nch + 2 * nvh * GDN_K + h * GDN_V;
    __global half *w_dst = w16 + ((ulong)h * wu_stride + first) * GDN_K;
    __global half *u_dst = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
    for (uint d_half = 0; d_half < GDN_K; d_half += 64) {
      float8 w0 = (float8)(0.0f), w1 = (float8)(0.0f), w2 = (float8)(0.0f), w3 = (float8)(0.0f);
      float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);
      for (uint kk = 0; kk <= t0; kk += 16) {
        const uint c_t = kk + lane;
        const short8 aT = as_short8(convert_half8((float8)(
            lL[t0 + 0][c_t], lL[t0 + 1][c_t], lL[t0 + 2][c_t], lL[t0 + 3][c_t],
            lL[t0 + 4][c_t], lL[t0 + 5][c_t], lL[t0 + 6][c_t], lL[t0 + 7][c_t])));
        const float8 bgw0 = (float8)(bval[kk + 0] * gam_in[kk + 0], bval[kk + 1] * gam_in[kk + 1],
                                     bval[kk + 2] * gam_in[kk + 2], bval[kk + 3] * gam_in[kk + 3],
                                     bval[kk + 4] * gam_in[kk + 4], bval[kk + 5] * gam_in[kk + 5],
                                     bval[kk + 6] * gam_in[kk + 6], bval[kk + 7] * gam_in[kk + 7]);
        const float8 bgw1 = (float8)(bval[kk + 8] * gam_in[kk + 8], bval[kk + 9] * gam_in[kk + 9],
                                     bval[kk + 10] * gam_in[kk + 10], bval[kk + 11] * gam_in[kk + 11],
                                     bval[kk + 12] * gam_in[kk + 12], bval[kk + 13] * gam_in[kk + 13],
                                     bval[kk + 14] * gam_in[kk + 14], bval[kk + 15] * gam_in[kk + 15]);
        #define DO_W_COL(cb, wacc)                                                                                 \
          do {                                                                                                     \
            const int x_pos = (int)(d_half + (cb) * 16);                                                           \
            const float8 k0 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, x_pos, (int)kk))) * bgw0; \
            const float8 k1 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, x_pos, (int)(kk + 8)))) * bgw1; \
            (wacc) = dpas_f16(aT, xmx_pack_f16_b(k0, k1), (wacc));                                              \
          } while (0)
        DO_W_COL(0, w0);
        DO_W_COL(1, w1);
        DO_W_COL(2, w2);
        DO_W_COL(3, w3);
        #undef DO_W_COL
        if (d_half == 0) {
          const float8 bgu0 = (float8)(bval[kk + 0], bval[kk + 1], bval[kk + 2], bval[kk + 3],
                                       bval[kk + 4], bval[kk + 5], bval[kk + 6], bval[kk + 7]);
          const float8 bgu1 = (float8)(bval[kk + 8], bval[kk + 9], bval[kk + 10], bval[kk + 11],
                                       bval[kk + 12], bval[kk + 13], bval[kk + 14], bval[kk + 15]);
          #define DO_U_COL(cb, uacc)                                                                               \
            do {                                                                                                   \
              const int x_pos = (int)((cb) * 16);                                                                  \
              const float8 v0 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_v, len, pitch_u, x_pos, (int)kk))) * bgu0; \
              const float8 v1 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_v, len, pitch_u, x_pos, (int)(kk + 8)))) * bgu1; \
              (uacc) = dpas_f16(aT, xmx_pack_f16_b(v0, v1), (uacc));                                            \
            } while (0)
          DO_U_COL(0, u0);
          DO_U_COL(1, u1);
          DO_U_COL(2, u2);
          DO_U_COL(3, u3);
          #undef DO_U_COL
        }
      }
      sg_store_f16_8x16(w_dst, w_k, len, w_k, (int)(d_half + 0),  (int)t0, w0);
      sg_store_f16_8x16(w_dst, w_k, len, w_k, (int)(d_half + 16), (int)t0, w1);
      sg_store_f16_8x16(w_dst, w_k, len, w_k, (int)(d_half + 32), (int)t0, w2);
      sg_store_f16_8x16(w_dst, w_k, len, w_k, (int)(d_half + 48), (int)t0, w3);
      if (d_half == 0) {
        sg_store_f16_8x16(u_dst, w_v, len, w_v, 0,  (int)t0, u0);
        sg_store_f16_8x16(u_dst, w_v, len, w_v, 16, (int)t0, u1);
        sg_store_f16_8x16(u_dst, w_v, len, w_v, 32, (int)t0, u2);
        sg_store_f16_8x16(u_dst, w_v, len, w_v, 48, (int)t0, u3);
      }
    }
  }
}

#define MAT_SLM_STEP16(src, src_p, k16, SBA, SBB, r0, a0, a1, a2, a3, b0, b1, b2, b3) \
  do {                                                                                 \
    ushort abuf[32];                                                                   \
    sg_load_rows32((__global const ushort *)(src), w_k, n, (src_p), d0 + (k16), (r0), abuf); \
    const short8 ma0 = as_short8(vload8(0, abuf));                                     \
    const short8 ma1 = as_short8(vload8(1, abuf));                                     \
    (a0) = dpas_f16(ma0, (SBA), (a0));                                                 \
    (a1) = dpas_f16(ma1, (SBA), (a1));                                                 \
    (b0) = dpas_f16(ma0, (SBB), (b0));                                                 \
    (b1) = dpas_f16(ma1, (SBB), (b1));                                                 \
    if ((r0) + 16 < n) {                                                               \
      const short8 ma2 = as_short8(vload8(2, abuf));                                   \
      const short8 ma3 = as_short8(vload8(3, abuf));                                   \
      (a2) = dpas_f16(ma2, (SBA), (a2));                                               \
      (a3) = dpas_f16(ma3, (SBA), (a3));                                               \
      (b2) = dpas_f16(ma2, (SBB), (b2));                                               \
      (b3) = dpas_f16(ma3, (SBB), (b3));                                               \
    }                                                                                  \
  } while (0)

#define SLM_REDUCE_ROW(slot, r_i, c_i) \
  ((lRed[(slot)][0][(r_i)][(c_i)] + lRed[(slot)][1][(r_i)][(c_i)]) + \
   (lRed[(slot)][2][(r_i)][(c_i)] + lRed[(slot)][3][(r_i)][(c_i)]))

#define STORE_REDUCED_TILE16(slot, is_w, dst_base, dst_p, r0, c_x) \
  do {                                                             \
    const float8 rsum = (float8)(                                  \
        SLM_REDUCE_ROW((slot), rb + 0, lane), SLM_REDUCE_ROW((slot), rb + 1, lane), \
        SLM_REDUCE_ROW((slot), rb + 2, lane), SLM_REDUCE_ROW((slot), rb + 3, lane), \
        SLM_REDUCE_ROW((slot), rb + 4, lane), SLM_REDUCE_ROW((slot), rb + 5, lane), \
        SLM_REDUCE_ROW((slot), rb + 6, lane), SLM_REDUCE_ROW((slot), rb + 7, lane)); \
    const float8 out_v = (is_w)                                    \
        ? (convert_float8(as_half8(sg_load_16b_8x16((dst_base), w_v, n, (dst_p), (c_x), (int)((r0) + rb)))) - rsum) \
        : (vload8(((r0) + rb) >> 3, g_in) * rsum);                 \
    sg_store_f16_8x16((dst_base), w_v, n, (dst_p), (c_x), (int)((r0) + rb), out_v); \
  } while (0)

#define REDUCE_CHUNK_HALF16(src, src_p, r0, is_w, dst_base, dst_p, end_bar) \
  do {                                                                      \
    if ((r0) < n) {                                                         \
      float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f); \
      float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f); \
      MAT_SLM_STEP16((src), (src_p), 0,  sb01a, sb01b, (r0), a0, a1, a2, a3, b0, b1, b2, b3); \
      MAT_SLM_STEP16((src), (src_p), 16, sb23a, sb23b, (r0), a0, a1, a2, a3, b0, b1, b2, b3); \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 0,  lane, a0);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 8,  lane, a1);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 16, lane, a2);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 24, lane, a3);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 0,  lane, b0);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 8,  lane, b1);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 16, lane, b2);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 24, lane, b3);                    \
    }                                                                       \
    barrier(CLK_LOCAL_MEM_FENCE);                                           \
    if ((r0) + rb < n) {                                                    \
      STORE_REDUCED_TILE16(0, (is_w), (dst_base), (dst_p), (r0), c_xa);     \
      STORE_REDUCED_TILE16(1, (is_w), (dst_base), (dst_p), (r0), c_xb);     \
    }                                                                       \
    if (end_bar) barrier(CLK_LOCAL_MEM_FENCE);                              \
  } while (0)

// Grid: (nvh, GDN_V / 32, 1), local: 64 (4 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdp_state_recur(__global const half *u16, uint nch, __global const half *w16,
                                        __global half *u_wy, ulong wu_stride, __global float *S, uint nvh,
                                        uint total_steps, __global half *raw16, __global const half *kt16,
                                        __global const float *gam, uint max_chunks) {
  if (!total_steps) return;
  const uint h = get_group_id(0), cb = get_group_id(1);
  const uint sg_d = sg_id(), lane = sg_lane();
  const uint d0 = sg_d * 32, c_a = cb * 32 + lane;
  const int c_xa = (int)(cb * 32), c_xb = (int)(cb * 32 + 16);

  __global float *sc_a = S + ((ulong)h * GDN_V + c_a) * GDN_K + d0;
  __global float *sc_b = sc_a + 16 * GDN_K;
  float8 s0a = vload8(0, sc_a), s1a = vload8(1, sc_a), s2a = vload8(2, sc_a), s3a = vload8(3, sc_a);
  float8 s0b = vload8(0, sc_b), s1b = vload8(1, sc_b), s2b = vload8(2, sc_b), s3b = vload8(3, sc_b);

  __local float lRed[2][4][32][16];
  const uint pitch_u = nch * 2, pitch_raw = nvh * GDN_V * 2, w_k = GDN_K * 2, w_v = GDN_V * 2, kt_p = GDN_CHUNK * 2;
  const uint rb = sg_d * 8;

  for (uint t = 0; t < total_steps; t += GDN_CHUNK) {
    const uint n = min((uint)GDN_CHUNK, total_steps - t), first = t;
    const uint chunk_idx = t / GDN_CHUNK;
    __global const half *q_base = u16 + (ulong)first * nch + h * GDN_K;
    __global const half *w_base = w16 + ((ulong)h * wu_stride + first) * GDN_K;
    __global half *u_base = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
    __global half *r_base = raw16 + ((ulong)first * nvh + h) * GDN_V;
    __global const half *kt_base = kt16 + ((ulong)h * max_chunks + chunk_idx) * GDN_K * GDN_CHUNK;
    __global const float *g_in = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    __global const float *g_ex = g_in + GDN_CHUNK;

    const int8 sb01a = xmx_pack_f16_b(s0a, s1a), sb23a = xmx_pack_f16_b(s2a, s3a);
    const int8 sb01b = xmx_pack_f16_b(s0b, s1b), sb23b = xmx_pack_f16_b(s2b, s3b);

    REDUCE_CHUNK_HALF16(w_base, w_k, 0,  1, u_base, w_v, 1);
    REDUCE_CHUNK_HALF16(w_base, w_k, 32, 1, u_base, w_v, 1);
    REDUCE_CHUNK_HALF16(q_base, pitch_u, 0,  0, r_base, pitch_raw, 1);
    REDUCE_CHUNK_HALF16(q_base, pitch_u, 32, 0, r_base, pitch_raw, 0);

    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    const float bdec = g_in[n - 1];
    s0a *= bdec; s1a *= bdec; s2a *= bdec; s3a *= bdec;
    s0b *= bdec; s1b *= bdec; s2b *= bdec; s3b *= bdec;
    for (uint t0 = 0; t0 < n; t0 += 16) {
      ushort kt_buf[32];
      sg_load_rows32((__global const ushort *)kt_base, kt_p, GDN_K, kt_p, t0, d0, kt_buf);
      const short8 ak0 = as_short8(vload8(0, kt_buf));
      const short8 ak1 = as_short8(vload8(1, kt_buf));
      const short8 ak2 = as_short8(vload8(2, kt_buf));
      const short8 ak3 = as_short8(vload8(3, kt_buf));
      const float8 ge0 = vload8(t0 >> 3, g_ex);
      const float8 da0 = convert_float8(as_half8(sg_load_16b_8x16(u_base, w_v, n, w_v, c_xa, (int)t0))) * ge0;
      const float8 db0 = convert_float8(as_half8(sg_load_16b_8x16(u_base, w_v, n, w_v, c_xb, (int)t0))) * ge0;
      const float8 ge1 = (t0 + 8 < n) ? vload8((t0 + 8) >> 3, g_ex) : (float8)(0.0f);
      const float8 da1 = (t0 + 8 < n)
          ? convert_float8(as_half8(sg_load_16b_8x16(u_base, w_v, n, w_v, c_xa, (int)(t0 + 8)))) * ge1
          : (float8)(0.0f);
      const float8 db1 = (t0 + 8 < n)
          ? convert_float8(as_half8(sg_load_16b_8x16(u_base, w_v, n, w_v, c_xb, (int)(t0 + 8)))) * ge1
          : (float8)(0.0f);
      const int8 bDa = xmx_pack_f16_b(da0, da1);
      const int8 bDb = xmx_pack_f16_b(db0, db1);
      s0a = dpas_f16(ak0, bDa, s0a);
      s1a = dpas_f16(ak1, bDa, s1a);
      s2a = dpas_f16(ak2, bDa, s2a);
      s3a = dpas_f16(ak3, bDa, s3a);
      s0b = dpas_f16(ak0, bDb, s0b);
      s1b = dpas_f16(ak1, bDb, s1b);
      s2b = dpas_f16(ak2, bDb, s2b);
      s3b = dpas_f16(ak3, bDb, s3b);
    }
  }

  vstore8(s0a, 0, sc_a);
  vstore8(s1a, 1, sc_a);
  vstore8(s2a, 2, sc_a);
  vstore8(s3a, 3, sc_a);
  vstore8(s0b, 0, sc_b);
  vstore8(s1b, 1, sc_b);
  vstore8(s2b, 2, sc_b);
  vstore8(s3b, 3, sc_b);
}

#undef MAT_SLM_STEP16
#undef SLM_REDUCE_ROW
#undef STORE_REDUCED_TILE16
#undef REDUCE_CHUNK_HALF16

// Grid: (nvh, ceil(3*rows / 64), 1), local: 64 (4 sub-groups x 16 lanes).
// Writes FP32 raw[token][h][0..63] for each step with step % 3 == 2.
REQD_SG __kernel void p_gdp_intra_raw(__global const half *u16, uint nch, __global const float *gb,
                                      __global const half *u_wy, ulong wu_stride, uint nvh, uint total_steps,
                                      __global const half *raw16, __global float *raw) {
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - chunk0);
  const uint first = chunk0;
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float exp_g[GDN_CHUNK];
  exp_g[lid] = (lid < len) ? exp(gb[(ulong)(first + lid) * 2 * nvh + h]) : 1.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint pitch_u = nch * 2, pitch_raw = nvh * GDN_V * 2, w_k = GDN_K * 2, w_v = GDN_V * 2;
  __global const half *q_base = u16 + (ulong)first * nch + h * GDN_K;
  __global const half *k_base = q_base + nvh * GDN_K;
  __global const half *d_base = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
  __global const half *r_base = raw16 + ((ulong)first * nvh + h) * GDN_V;

  for (uint pass = 0; pass < 2; pass++) {
    const uint rb_idx = pass ? (7 - sg) : sg;
    const uint r_sg = rb_idx * 8;
    if (r_sg >= len) continue;
    const uint c_lim = rb_idx >> 1;

    float8 mq0 = (float8)(0.0f), mq1 = (float8)(0.0f), mq2 = (float8)(0.0f), mq3 = (float8)(0.0f);
    for (uint dd = 0; dd < GDN_K; dd += 16) {
      const short8 aQ = sg_load_16b_8x16(q_base, w_k, len, pitch_u, (int)dd, (int)r_sg);
      mq0 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 0), mq0);
      if (1 <= c_lim) mq1 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 16), mq1);
      if (2 <= c_lim) mq2 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 32), mq2);
      if (3 <= c_lim) mq3 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 48), mq3);
    }

    #define M_DEC(m) \
      ((r_sg + (m) < len && j <= r_sg + (m)) ? ((j == r_sg + (m)) ? (p = 1.0f) : (p *= ((m) > 0 ? exp_g[r_sg + (m)] : 1.0f))) : 0.0f)
    #define SCALE_MQ(cp, acc)                                                             \
      do {                                                                                \
        if ((cp) <= c_lim) {                                                              \
          const uint j = (cp) * 16 + lane;                                                \
          float p = 1.0f;                                                                 \
          if (j < r_sg) {                                                                 \
            for (uint k = j + 1; k <= r_sg; k++) p *= exp_g[k];                           \
          }                                                                               \
          const float d0 = M_DEC(0), d1 = M_DEC(1), d2 = M_DEC(2), d3 = M_DEC(3),         \
                      d4 = M_DEC(4), d5 = M_DEC(5), d6 = M_DEC(6), d7 = M_DEC(7);         \
          (acc) *= (float8)(d0, d1, d2, d3, d4, d5, d6, d7);                              \
        }                                                                                 \
      } while (0)
    SCALE_MQ(0, mq0);
    SCALE_MQ(1, mq1);
    SCALE_MQ(2, mq2);
    SCALE_MQ(3, mq3);
    #undef SCALE_MQ
    #undef M_DEC

    float8 o0 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_v, len, pitch_raw, 0,  (int)r_sg)));
    float8 o1 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_v, len, pitch_raw, 16, (int)r_sg)));
    float8 o2 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_v, len, pitch_raw, 32, (int)r_sg)));
    float8 o3 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_v, len, pitch_raw, 48, (int)r_sg)));

    #define DO_MQ_DELTA(cp, mqv)                                                                 \
      if ((cp) <= c_lim) {                                                                       \
        const short8 aM = as_short8(convert_half8((mqv)));                                       \
        const int k0 = (int)((cp) * 16);                                                         \
        o0 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_v, len, w_v, 0,  k0), o0);                  \
        o1 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_v, len, w_v, 16, k0), o1);                  \
        o2 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_v, len, w_v, 32, k0), o2);                  \
        o3 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_v, len, w_v, 48, k0), o3);                  \
      }
    DO_MQ_DELTA(0, mq0);
    DO_MQ_DELTA(1, mq1);
    DO_MQ_DELTA(2, mq2);
    DO_MQ_DELTA(3, mq3);
    #undef DO_MQ_DELTA

    const float scale = rsqrt((float)GDN_K);
    o0 *= scale; o1 *= scale; o2 *= scale; o3 *= scale;

    float r0[8], r1[8], r2[8], r3[8];
    vstore8(o0, 0, r0); vstore8(o1, 0, r1); vstore8(o2, 0, r2); vstore8(o3, 0, r3);
    for (uint m = 0; m < 8; m++) {
      const uint step = first + r_sg + m;
      if (step < total_steps && (step % GDN_U) == (GDN_U - 1)) {
        const ulong tok = step / GDN_U;
        __global float *dst = raw + (tok * nvh + h) * GDN_V;
        dst[0  + lane] = r0[m];
        dst[16 + lane] = r1[m];
        dst[32 + lane] = r2[m];
        dst[48 + lane] = r3[m];
      }
    }
  }
}

#else
__kernel void p_gdp_conv_pack_wy(void) {}
__kernel void p_gdp_pack_wy(void) {}
__kernel void p_gdp_wy_prep(void) {}
__kernel void p_gdp_state_recur(void) {}
__kernel void p_gdp_intra_raw(void) {}
#endif
