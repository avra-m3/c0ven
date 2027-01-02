// Hyper-connection projection and residual normalization during decode.
#pragma once

#include "hc.h"
#include "math.h"

// The low-rank BF16 input is zero-padded to eight rows. The value-major projection puts
// all stream gates together. Each group mixes 32 outputs in stream order for BF16 and A8.
static inline void hc_up_mix_xmx_impl(__global const ushort *W, __global const ushort *lrb,
                                      __global const float *n, __global const StepPlan *plan, __global float *x,
                                      __global uchar *xa, __global ushort *xb, __local float xs[STEP_ROWS][32]) {
  const uint lane = sg_lane(), n0 = (get_group_id(0) * UPM_SGS + sg_id()) * XMX_LANES, ntok = plan->nrows;
  const uint tiles = (ntok + 7) / 8;
  float8 acc[STEP_ROWS / 8];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) acc[t] = (float8)0.0f;
  for (uint k = 0; k < Q_HC_LR; k += 16) {
    const int8 b = xmx_load_b(W, Q_HC_LR, Q_HC_DIM, Q_HC_LR, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(lrb, Q_HC_LR, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  // Lane l holds a_s[i] for s = l % 4, i = n0 / 4 + l / 4.
  const uint s = lane % Q_HC, i = n0 / Q_HC + lane / Q_HC;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint j = 0; j < 8; j++) {
      const uint m = 8 * t + j;
      if (m >= ntok) break;
      float term = n[(ulong)m * Q_HC_DIM + s * Q_EMBD + i] * sigmoid(r[j]);
      float mix = 0.0f;
      for (uint q = 0; q < Q_HC; q++) mix += sub_group_shuffle(term, (lane & ~3u) + q);
      if (s == 0) {
        x[(ulong)m * Q_EMBD + i] = mix * Q_HC_MEAN;
        xb[(ulong)m * Q_EMBD + i] = f32_to_bf16(mix * Q_HC_MEAN);
        xs[m][i % 32] = mix * Q_HC_MEAN;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint m = sg_id(); m < ntok; m += UPM_SGS)
    xmx_a8_store(xs[m], xa + (ulong)m * (Q_EMBD + Q_EMBD / 8), Q_EMBD, get_group_id(0));
}

static inline void hc_combine_norm_impl(__global const float *P, uint ncards, uint width,
                                        __global const float *inject, uint inj_stride, __global const float *gamma,
                                        __global const StepPlan *plan, __global float *R, __global float *out,
                                        __global ushort *outb, __local float red[64]) {
  uint s = get_group_id(0), r = get_group_id(1);
  if (r >= plan->nrows) return;
  const float g = hc_gain(inject[r * inj_stride + s]);
  ulong base = (ulong)r * Q_HC_DIM + (ulong)s * Q_EMBD;
  // Every load first, so they are in flight together (P may be in host memory), then the updates.
  float v[Q_EMBD / 256], y[Q_EMBD / 256], y1[Q_EMBD / 256];
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    uint i = get_local_id(0) + 256 * k;
    v[k] = R[base + i];
    y[k] = P[(ulong)r * Q_EMBD + i];
    y1[k] = ncards > 1 ? P[((ulong)width + r) * Q_EMBD + i] : 0.0f;
  }
  float ss = 0.0f;
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    uint i = get_local_id(0) + 256 * k;
    float yy = y[k];
    if (ncards > 1) yy += y1[k];
    v[k] = hc_update(v[k], yy, g);
    R[base + i] = v[k];
    ss += v[k] * v[k];
  }
  float rs = hc_rms(ss, Q_EMBD, Q_EPS, red);
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    uint i = get_local_id(0) + 256 * k;
    float o = v[k] * rs * gamma[s * Q_EMBD + i];
    out[base + i] = o;
    outb[base + i] = f32_to_bf16(o);
  }
}
