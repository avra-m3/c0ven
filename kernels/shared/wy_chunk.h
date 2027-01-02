// The Xe2 WY transform for 64 updates, 128 key channels and 64 or 128 value channels.
// Model kernels supply run offsets and the W and U planes. All pitches in block IO are bytes.
#pragma once

#include "gdn_wy.h"

typedef struct {
  float lower[GDN_CHUNK][GDN_CHUNK + 1];
  float inverse_tmp[32][33];
  float decay[GDN_CHUNK], prefix[GDN_CHUNK], beta[GDN_CHUNK];
  ushort transpose[8][16][17];
} WyScratch;

static inline void wy_prepare(__global const half *u16, uint nch, __global const float *gb, uint nkh, uint nvh,
                              uint first, uint len, uint chunk_idx, __global half *w16, __global half *u_wy,
                              ulong wu_stride, __global half *kt16, __global float *gam, uint max_chunks,
                              __local WyScratch *scratch) {
  const uint h = get_group_id(0), kh = h % nkh;
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();
  __local float (*lL)[GDN_CHUNK + 1] = scratch->lower;
  __local ushort (*lKt)[16][17] = scratch->transpose;
  __local float *exp_g = scratch->decay, *gam_in = scratch->prefix, *bval = scratch->beta;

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

  if (lid < GDN_CHUNK) {
    __global float *g_dst = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    g_dst[lid] = gam_in[lid];
    g_dst[GDN_CHUNK + lid] = (lid < len) ? lL[len - 1][lid] : 0.0f;
  }

  const uint t0 = sg * 8;
  const uint pitch_u = nch * 2, w_k = GDN_K * 2, w_v = GDN_V * 2, kt_p = GDN_CHUNK * 2;
  __global const half *k_base = u16 + (ulong)first * nch + (nkh + kh) * GDN_K;

  // Each key head is shared by nvh / nkh value heads. Transpose once.
  if (h < nkh) {
    __global half *kt_base = kt16 + ((ulong)kh * max_chunks + chunk_idx) * GDN_K * GDN_CHUNK;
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

  // M_kk = tril_strict(K @ K^T) scaled by beta * dec via dpas_f16 (k=16).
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
  const float8 dots[4] = {kk0, kk1, kk2, kk3};
  __attribute__((opencl_unroll_hint)) for (uint c = 0; c < 4; ++c) {
    const uint j = 16 * c + lane;
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; ++m) {
      const uint i = t0 + m;
      if (j < i && i < len) lL[i][j] *= bval[i] * dots[c][m];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  gdn_wy_invert64(lL, scratch->inverse_tmp);

  // W = inverse @ (beta * prefix * K), U = inverse @ (beta * V).
  if (t0 >= len) return;
  __global const half *v_base = u16 + (ulong)first * nch + 2 * nkh * GDN_K + h * GDN_V;
  __global half *w_dst = w16 + ((ulong)h * wu_stride + first) * GDN_K;
  __global half *u_dst = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
  for (uint d = 0; d < GDN_K; d += 64) {
    float8 w[4] = {0}, u[4] = {0};
    for (uint kk = 0; kk <= t0; kk += 16) {
      const uint col = kk + lane;
      const short8 a = as_short8(convert_half8((float8)(
          lL[t0 + 0][col], lL[t0 + 1][col], lL[t0 + 2][col], lL[t0 + 3][col],
          lL[t0 + 4][col], lL[t0 + 5][col], lL[t0 + 6][col], lL[t0 + 7][col])));
      const float8 b0 = vload8(0, bval + kk), b1 = vload8(1, bval + kk);
      const float8 g0 = b0 * vload8(0, gam_in + kk), g1 = b1 * vload8(1, gam_in + kk);
      __attribute__((opencl_unroll_hint)) for (uint c = 0; c < 4; ++c) {
        const int x = (int)(d + 16 * c);
        const float8 k0 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, x, (int)kk))) * g0;
        const float8 k1 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_k, len, pitch_u, x, (int)kk + 8))) * g1;
        w[c] = dpas_f16(a, xmx_pack_f16_b(k0, k1), w[c]);
        if (d < GDN_V) {
          const float8 v0 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_v, len, pitch_u, x, (int)kk))) * b0;
          const float8 v1 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_v, len, pitch_u, x, (int)kk + 8))) * b1;
          u[c] = dpas_f16(a, xmx_pack_f16_b(v0, v1), u[c]);
        }
      }
    }
    __attribute__((opencl_unroll_hint)) for (uint c = 0; c < 4; ++c) {
      const int x = (int)(d + 16 * c);
      sg_store_f16_8x16(w_dst, w_k, len, w_k, x, (int)t0, w[c]);
      if (d < GDN_V) sg_store_f16_8x16(u_dst, w_v, len, w_v, x, (int)t0, u[c]);
    }
  }
}

static inline void wy_recur(__global const half *u16, uint nch, __global const half *w16, __global half *u_wy,
                            ulong wu_stride, __global float *S, uint nkh, uint nvh, uint row0, uint total_steps,
                            uint chunk_off, __global half *raw16, __global const half *kt16,
                            __global const float *gam, uint max_chunks, __local float lRed[2][4][32][16]) {
  if (!total_steps) return;
  const uint h = get_group_id(0), kh = h % nkh, cb = get_group_id(1);
  const uint sg_d = sg_id(), lane = sg_lane();
  const uint d0 = sg_d * 32, c_a = cb * 32 + lane;
  const int c_xa = (int)(cb * 32), c_xb = (int)(cb * 32 + 16);

  __global float *sc_a = S + ((ulong)h * GDN_V + c_a) * GDN_K + d0;
  __global float *sc_b = sc_a + 16 * GDN_K;
  float8 s0a = vload8(0, sc_a), s1a = vload8(1, sc_a), s2a = vload8(2, sc_a), s3a = vload8(3, sc_a);
  float8 s0b = vload8(0, sc_b), s1b = vload8(1, sc_b), s2b = vload8(2, sc_b), s3b = vload8(3, sc_b);

  const uint pitch_u = nch * 2, pitch_raw = nvh * GDN_V * 2, w_k = GDN_K * 2, w_v = GDN_V * 2, kt_p = GDN_CHUNK * 2;
  const uint rb = sg_d * 8;

  for (uint t = 0; t < total_steps; t += GDN_CHUNK) {
    const uint n = min((uint)GDN_CHUNK, total_steps - t), first = row0 + t;
    const uint chunk_idx = chunk_off + t / GDN_CHUNK;
    __global const half *q_base = u16 + (ulong)first * nch + kh * GDN_K;
    __global const half *w_base = w16 + ((ulong)h * wu_stride + first) * GDN_K;
    __global half *u_base = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
    __global half *r_base = raw16 + ((ulong)first * nvh + h) * GDN_V;
    __global const half *kt_base = kt16 + ((ulong)kh * max_chunks + chunk_idx) * GDN_K * GDN_CHUNK;
    __global const float *g_in = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    __global const float *g_ex = g_in + GDN_CHUNK;

    const int8 sb01a = xmx_pack_f16_b(s0a, s1a), sb23a = xmx_pack_f16_b(s2a, s3a);
    const int8 sb01b = xmx_pack_f16_b(s0b, s1b), sb23b = xmx_pack_f16_b(s2b, s3b);

    GDN_REDUCE_CHUNK_HALF16(w_base, w_k, w_k, 0,  1, u_base, w_v, w_v, 1);
    GDN_REDUCE_CHUNK_HALF16(w_base, w_k, w_k, 32, 1, u_base, w_v, w_v, 1);
    GDN_REDUCE_CHUNK_HALF16(q_base, w_k, pitch_u, 0,  0, r_base, w_v, pitch_raw, 1);
    GDN_REDUCE_CHUNK_HALF16(q_base, w_k, pitch_u, 32, 0, r_base, w_v, pitch_raw, 0);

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

// One SIMD16 sub-group produces eight rows, each lane holding one channel per 16-column tile.
static inline void wy_intra(__global const half *u16, uint nch, __global const half *u_wy, ulong wu_stride,
                            uint nkh, uint nvh, uint first, uint len, __global const half *raw16,
                            __local const float *exp_g, uint r_sg, float8 out[GDN_V / 16]) {
  const uint h = get_group_id(0), kh = h % nkh, lane = sg_lane(), c_lim = r_sg / 16;
  const uint pitch_u = nch * 2, pitch_raw = nvh * GDN_V * 2, w_k = GDN_K * 2, w_v = GDN_V * 2;
  __global const half *q_base = u16 + (ulong)first * nch + kh * GDN_K;
  __global const half *k_base = q_base + nkh * GDN_K;
  __global const half *d_base = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
  __global const half *r_base = raw16 + ((ulong)first * nvh + h) * GDN_V;

  float8 mq0 = (float8)(0.0f), mq1 = (float8)(0.0f), mq2 = (float8)(0.0f), mq3 = (float8)(0.0f);
  for (uint dd = 0; dd < GDN_K; dd += 16) {
    const short8 aQ = sg_load_16b_8x16(q_base, w_k, len, pitch_u, (int)dd, (int)r_sg);
    mq0 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 0), mq0);
    if (1 <= c_lim) mq1 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 16), mq1);
    if (2 <= c_lim) mq2 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 32), mq2);
    if (3 <= c_lim) mq3 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_k, len, pitch_u, dd, 48), mq3);
  }

  GDN_SCALE_MQ(0, mq0);
  GDN_SCALE_MQ(1, mq1);
  GDN_SCALE_MQ(2, mq2);
  GDN_SCALE_MQ(3, mq3);

  const float8 mq[4] = {mq0, mq1, mq2, mq3};
  __attribute__((opencl_unroll_hint)) for (uint c = 0; c < GDN_V / 16; ++c) {
    const int x = (int)(16 * c);
    float8 o = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_v, len, pitch_raw, x, (int)r_sg)));
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < 4; ++k)
      if (k <= c_lim)
        o = dpas_f16(as_short8(convert_half8(mq[k])), sg_load_16b_vnni(d_base, w_v, len, w_v, x, (int)(16 * k)), o);
    out[c] = o * rsqrt((float)GDN_K);
  }
}
