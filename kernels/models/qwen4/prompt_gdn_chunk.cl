// TF32 XMX block form of the Qwen4 prompt DeltaNet recurrence on Xe2. A block never crosses a sequence boundary.
#include "builtins.h"
#include "layout.h"

#define B Q_GDN_CHUNK
#define C Q_GDN_COLS
#define PANEL 8
#define STRIDE Q_GDN_COEFS

#ifndef ENGINE_HPG

// Groups (nvh, ceil(T / 64), runs), 128 work-items (8 sub-groups). Sub-group sg owns rows sg*8..sg*8+7.
// Writes row[0..63] = exp(sum g) * (k_t.k_j), row[64..127] = exp(sum g) * (q_t.k_j), row[128] = entry decay,
// row[129] = exit decay.
REQD_SG __kernel void p_gdn_gram_xmx(__global const float *u, uint nch, __global const float *gb,
                                     uint nkh, uint nvh, __global const PromptPlan *runs, __global float *coef) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * B;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)B, run->n - chunk0), first = run->row0 + chunk0;
  const uint h = get_group_id(0), kh = h % nkh, lid = get_local_id(0), sg = sg_id(), lane = sg_lane();
  __local float gval[B], gsum[B], gexit[B];
  __local float lK[B][33], lQ[B][33];
  if (lid < len) gval[lid] = gb[(ulong)(first + lid) * 2 * nvh + h];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0) {
    float s = 0.0f;
    for (uint i = 0; i < len; i++) {
      s += gval[i];
      gsum[i] = s;
    }
    float e = 0.0f;
    for (int i = (int)len - 1; i >= 0; i--) {
      gexit[i] = e;
      e += gval[i];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint t0 = sg * PANEL;
  float8 kk[4] = {}, qk[4] = {};
  for (uint d0 = 0; d0 < Q_GDN_D; d0 += 32) {
    for (uint idx = lid; idx < B * 32; idx += 128) {
      const uint tt = idx / 32, dd = idx % 32;
      if (tt < len) {
        __global const float *row_u = u + (ulong)(first + tt) * nch + kh * Q_GDN_D + d0;
        lQ[tt][dd] = row_u[dd];
        lK[tt][dd] = row_u[nkh * Q_GDN_D + dd];
      } else {
        lQ[tt][dd] = 0.0f;
        lK[tt][dd] = 0.0f;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint dd = 0; dd < 32; dd += 8) {
      const uint r0 = t0 + (lane / 8), col = dd + (lane % 8);
      const float4 ak = (float4)(lK[r0][col], lK[r0 + 2][col], lK[r0 + 4][col], lK[r0 + 6][col]);
      const float4 aq = (float4)(lQ[r0][col], lQ[r0 + 2][col], lQ[r0 + 4][col], lQ[r0 + 6][col]);
      for (uint jb = 0; jb <= sg / 2; jb++) {
        const uint j = jb * 16 + lane;
        const float8 bk = (float8)(lK[j][dd], lK[j][dd + 1], lK[j][dd + 2], lK[j][dd + 3],
                                   lK[j][dd + 4], lK[j][dd + 5], lK[j][dd + 6], lK[j][dd + 7]);
        kk[jb] = dpas_tf32(ak, bk, kk[jb]);
        qk[jb] = dpas_tf32(aq, bk, qk[jb]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  for (uint jb = 0; jb < 4; jb++) {
    const uint j = jb * 16 + lane;
    float karr[PANEL], qarr[PANEL];
    vstore8(kk[jb], 0, karr);
    vstore8(qk[jb], 0, qarr);
    float logd = 0.0f;
    if (jb <= sg / 2 && j < t0) {
      for (uint k = j + 1; k <= t0; k++) logd += gval[k];
    }
    for (uint m = 0; m < PANEL; m++) {
      const uint ti = t0 + m;
      if (ti >= len) break;
      __global float *row = coef + (ulong)(first + ti) * nch + h * STRIDE;
      if (jb > sg / 2 || j > ti) {
        row[j] = 0.0f;
        row[B + j] = 0.0f;
      } else {
        if (m > 0) logd = (j < ti) ? (logd + gval[ti]) : 0.0f;
        const float dec = exp(logd);
        row[j] = karr[m] * dec;
        row[B + j] = qarr[m] * dec;
      }
    }
  }
  if (lane == 0) {
    for (uint m = 0; m < PANEL; m++) {
      const uint ti = t0 + m;
      if (ti >= len) break;
      __global float *row = coef + (ulong)(first + ti) * nch + h * STRIDE;
      row[2 * B] = exp(gsum[ti]);
      row[2 * B + 1] = exp(gexit[ti]);
    }
  }
}

// Groups (nvh, Q_GDN_D / 16, runs), 128 work-items (8 sub-groups). Each sub-group holds 16 state rows in registers
// across 16 value columns (one per lane), and owns an 8-row panel in the chunk solve.
REQD_SG __kernel void p_gdn_chunk_xmx(__global const float *u, uint nch, __global const float *gb,
                                      __global const float *coef, __global float *S, ulong slot_stride,
                                      uint nkh, uint nvh, __global const PromptPlan *runs, __global float *raw) {
  __global const PromptPlan *run = runs + get_group_id(2);
  if (!run->n) return;
  const uint h = get_group_id(0), kh = h % nkh, cb = get_group_id(1);
  const uint sg = sg_id(), lane = sg_lane(), c = cb * C + lane, d0 = sg * 16;
  __global float *sc = S + run->slot * slot_stride + ((ulong)h * Q_GDN_D + c) * Q_GDN_D + d0;
  float8 s_lo = vload8(0, sc);
  float8 s_hi = vload8(1, sc);
  __local float sk_buf[B][17], sq_buf[B][17], delta[B][17], part_k[8][8][17], part_q[8][8][17];
  const float scale = rsqrt((float)Q_GDN_D);

  for (uint t = 0; t < run->n; t += B) {
    const uint n = min((uint)B, run->n - t), first = run->row0 + t;
    __global const float *q = u + (ulong)first * nch + kh * Q_GDN_D;
    __global const float *k = q + nkh * Q_GDN_D;
    __global const float *v = u + (ulong)first * nch + (2 * nkh + h) * Q_GDN_D + c;
    __global const float *a = coef + (ulong)first * nch + h * STRIDE;

    for (uint p = 0; p * PANEL < n; p++) {
      const uint r0 = p * PANEL + (lane / 8), col = d0 + (lane % 8);
      const float4 ak0 = (float4)(r0 + 0 < n ? k[(r0 + 0) * nch + col] : 0.0f,
                                  r0 + 2 < n ? k[(r0 + 2) * nch + col] : 0.0f,
                                  r0 + 4 < n ? k[(r0 + 4) * nch + col] : 0.0f,
                                  r0 + 6 < n ? k[(r0 + 6) * nch + col] : 0.0f);
      const float4 ak1 = (float4)(r0 + 0 < n ? k[(r0 + 0) * nch + col + 8] : 0.0f,
                                  r0 + 2 < n ? k[(r0 + 2) * nch + col + 8] : 0.0f,
                                  r0 + 4 < n ? k[(r0 + 4) * nch + col + 8] : 0.0f,
                                  r0 + 6 < n ? k[(r0 + 6) * nch + col + 8] : 0.0f);
      const float4 aq0 = (float4)(r0 + 0 < n ? q[(r0 + 0) * nch + col] : 0.0f,
                                  r0 + 2 < n ? q[(r0 + 2) * nch + col] : 0.0f,
                                  r0 + 4 < n ? q[(r0 + 4) * nch + col] : 0.0f,
                                  r0 + 6 < n ? q[(r0 + 6) * nch + col] : 0.0f);
      const float4 aq1 = (float4)(r0 + 0 < n ? q[(r0 + 0) * nch + col + 8] : 0.0f,
                                  r0 + 2 < n ? q[(r0 + 2) * nch + col + 8] : 0.0f,
                                  r0 + 4 < n ? q[(r0 + 4) * nch + col + 8] : 0.0f,
                                  r0 + 6 < n ? q[(r0 + 6) * nch + col + 8] : 0.0f);
      float psk[PANEL], psq[PANEL];
      vstore8(dpas_tf32(ak1, s_hi, dpas_tf32(ak0, s_lo, (float8)(0.0f))), 0, psk);
      vstore8(dpas_tf32(aq1, s_hi, dpas_tf32(aq0, s_lo, (float8)(0.0f))), 0, psq);
      for (uint i = 0; i < PANEL; i++) {
        part_k[sg][i][lane] = psk[i];
        part_q[sg][i][lane] = psq[i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (p * PANEL + sg < n) {
        float sks = 0.0f, sqs = 0.0f;
        for (uint s = 0; s < 8; s++) {
          sks += part_k[s][sg][lane];
          sqs += part_q[s][sg][lane];
        }
        sk_buf[p * PANEL + sg][lane] = sks;
        sq_buf[p * PANEL + sg][lane] = sqs;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint lo = sg * PANEL, valid = lo < n ? min((uint)PANEL, n - lo) : 0u;
    float rhs[PANEL] = {}, out[PANEL] = {}, beta[PANEL] = {};
    for (uint i = 0; i < valid; i++) {
      const uint ti = lo + i;
      const float decay = a[ti * nch + 2 * B];
      beta[i] = gb[(ulong)(first + ti) * 2 * nvh + nvh + h];
      rhs[i] = beta[i] * (v[ti * nch] - decay * sk_buf[ti][lane]);
      out[i] = decay * sq_buf[ti][lane];
    }

    for (uint p = 0; p * PANEL < n; p++) {
      const uint j0 = p * PANEL;
      if (sg == p) {
        for (uint i = 0; i < valid; i++) {
          float sum = 0.0f;
          for (uint j = 0; j < i; j++) sum += a[(lo + i) * nch + j0 + j] * delta[j0 + j][lane];
          delta[lo + i][lane] = rhs[i] - beta[i] * sum;
        }
        for (uint i = valid; i < PANEL; i++) delta[lo + i][lane] = 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (sg > p && valid) {
        const float8 bd = (float8)(delta[j0][lane], delta[j0 + 1][lane], delta[j0 + 2][lane], delta[j0 + 3][lane],
                                   delta[j0 + 4][lane], delta[j0 + 5][lane], delta[j0 + 6][lane], delta[j0 + 7][lane]);
        const uint r0 = lo + (lane / 8), col = j0 + (lane % 8);
        const float4 akk = (float4)(r0 + 0 < n ? a[(r0 + 0) * nch + col] : 0.0f,
                                    r0 + 2 < n ? a[(r0 + 2) * nch + col] : 0.0f,
                                    r0 + 4 < n ? a[(r0 + 4) * nch + col] : 0.0f,
                                    r0 + 6 < n ? a[(r0 + 6) * nch + col] : 0.0f);
        float sub[PANEL];
        vstore8(dpas_tf32(akk, bd, (float8)(0.0f)), 0, sub);
        for (uint i = 0; i < valid; i++) rhs[i] -= beta[i] * sub[i];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid) {
      float8 ov = vload8(0, out);
      for (uint p = 0; p < sg; p++) {
        const uint j0 = p * PANEL;
        const float8 bd = (float8)(delta[j0][lane], delta[j0 + 1][lane], delta[j0 + 2][lane], delta[j0 + 3][lane],
                                   delta[j0 + 4][lane], delta[j0 + 5][lane], delta[j0 + 6][lane], delta[j0 + 7][lane]);
        const uint r0 = lo + (lane / 8), col = B + j0 + (lane % 8);
        const float4 aqk = (float4)(r0 + 0 < n ? a[(r0 + 0) * nch + col] : 0.0f,
                                    r0 + 2 < n ? a[(r0 + 2) * nch + col] : 0.0f,
                                    r0 + 4 < n ? a[(r0 + 4) * nch + col] : 0.0f,
                                    r0 + 6 < n ? a[(r0 + 6) * nch + col] : 0.0f);
        ov = dpas_tf32(aqk, bd, ov);
      }
      vstore8(ov, 0, out);
      for (uint i = 0; i < valid; i++) {
        const uint ti = lo + i;
        float sum = out[i];
        for (uint j = 0; j <= i; j++) sum += a[ti * nch + B + lo + j] * delta[lo + j][lane];
        raw[((ulong)(first + ti) * nvh + h) * Q_GDN_D + c] = sum * scale;
      }
    }

    const float bdec = a[(n - 1) * nch + 2 * B];
    s_lo *= bdec;
    s_hi *= bdec;
    for (uint p = 0; p * PANEL < n; p++) {
      const uint j0 = p * PANEL, tk = j0 + (lane % 8), dk = d0 + (lane / 8);
      const float ex = tk < n ? a[tk * nch + 2 * B + 1] : 0.0f;
      const float8 bd = (float8)(delta[j0][lane], delta[j0 + 1][lane], delta[j0 + 2][lane], delta[j0 + 3][lane],
                                 delta[j0 + 4][lane], delta[j0 + 5][lane], delta[j0 + 6][lane], delta[j0 + 7][lane]);
      const float4 alo = tk < n ? ex * (float4)(k[tk * nch + dk], k[tk * nch + dk + 2],
                                                k[tk * nch + dk + 4], k[tk * nch + dk + 6]) : (float4)(0.0f);
      const float4 ahi = tk < n ? ex * (float4)(k[tk * nch + dk + 8], k[tk * nch + dk + 10],
                                                k[tk * nch + dk + 12], k[tk * nch + dk + 14]) : (float4)(0.0f);
      s_lo = dpas_tf32(alo, bd, s_lo);
      s_hi = dpas_tf32(ahi, bd, s_hi);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  vstore8(s_lo, 0, sc);
  vstore8(s_hi, 1, sc);
}

#else

__kernel void p_gdn_gram_xmx(__global const float *u, uint nch, __global const float *gb,
                             uint nkh, uint nvh, __global const PromptPlan *runs, __global float *coef) {
  (void)u; (void)nch; (void)gb; (void)nkh; (void)nvh; (void)runs; (void)coef;
}

__kernel void p_gdn_chunk_xmx(__global const float *u, uint nch, __global const float *gb,
                              __global const float *coef, __global float *S, ulong slot_stride,
                              uint nkh, uint nvh, __global const PromptPlan *runs, __global float *raw) {
  (void)u; (void)nch; (void)gb; (void)coef; (void)S; (void)slot_stride; (void)nkh; (void)nvh; (void)runs; (void)raw;
}

#endif
