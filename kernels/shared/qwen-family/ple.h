// Layer-one PLE gates, normalization and dilated history.
#pragma once

#include "math.h"
#include "plan.h"

// The gate uses the dot product of the normalized key and residual of one stream.
static inline void ple_gate_row(__global const float *k, __global const float *R, __global const float *gk,
                                __global const float *gq, uint rows, __global float *gates, __local float red[64]) {
  uint s = get_group_id(0), r = get_group_id(1);
  if (r >= rows) return;
  __global const float *ks = k + (ulong)r * Q_HC_DIM + s * Q_EMBD;
  __global const float *rs = R + (ulong)r * Q_HC_DIM + s * Q_EMBD;
  float kk = 0.0f, rr = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) {
    kk += ks[i] * ks[i];
    rr += rs[i] * rs[i];
  }
  kk = rsqrt(wg_sum(kk, red) / (float)Q_EMBD + Q_EPS);
  rr = rsqrt(wg_sum(rr, red) / (float)Q_EMBD + Q_EPS);
  float dot = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0))
    dot += ks[i] * kk * gk[s * Q_EMBD + i] * rs[i] * rr * gq[s * Q_EMBD + i];
  float a = wg_sum(dot, red) * rsqrt((float)Q_EMBD);
  if (get_local_id(0) == 0) gates[r * Q_HC + s] = sigmoid(sign(a) * sqrt(fmax(fabs(a), 1e-6f)));
}

static inline void ple_norm_row(__global const float *v, __global const float *gates, __global const float *gc,
                                uint rows, __global float *N, __local float red[64]) {
  uint s = get_group_id(0), r = get_group_id(1);
  if (r >= rows) return;
  float gate = gates[r * Q_HC + s];
  __global const float *vr = v + (ulong)r * Q_EMBD;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) ss += gate * vr[i] * gate * vr[i];
  float rs = rsqrt(wg_sum(ss, red) / (float)Q_EMBD + Q_EPS);
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0))
    N[(ulong)r * Q_HC_DIM + s * Q_EMBD + i] = gate * vr[i] * rs * gc[s * Q_EMBD + i];
}

// A window reads its preceding rows from N. Only commit can publish accepted positions into the ring.
static inline void ple_history_step(__global const float *N, __global const float *v, __global const float *gates,
                                    __global const float *w, __global float *hist, ulong slot_stride,
                                    __global const StepPlan *plan, __global float *R) {
  uint ch = get_global_id(0);
  __global const float *k = w + ch * Q_GDN_CONV;
  const bool window = plan->window != 0;
  for (uint r = 0; r < plan->nrows; r++) {
    uint pos = plan->rows[r].pos;
    __global float *h = hist + plan->rows[r].slot * slot_stride;
    float nv[Q_GDN_HIST];
    for (uint jj = 0; jj < Q_GDN_HIST; jj++) {
      uint d = Q_PLE_DIL * (Q_GDN_HIST - jj);
      nv[jj] = window && r >= d && plan->rows[r - d].slot == plan->rows[r].slot
                   ? N[(ulong)(r - d) * Q_HC_DIM + ch]
                   : h[((pos + Q_PLE_HIST - d) % Q_PLE_HIST) * Q_HC_DIM + ch];
    }
    float nt = N[(ulong)r * Q_HC_DIM + ch];
    float acc = k[0] * nv[0];
    for (uint j = 1; j < Q_GDN_HIST; j++) acc += k[j] * nv[j];
    acc += k[Q_GDN_HIST] * nt;
    if (!window) h[(pos % Q_PLE_HIST) * Q_HC_DIM + ch] = nt;
    R[(ulong)r * Q_HC_DIM + ch] += gates[r * Q_HC + ch / Q_EMBD] * v[(ulong)r * Q_EMBD + ch % Q_EMBD] + silu(acc);
  }
}

// A run reads from its saved history before row zero and from N for the rest of the convolution.
static inline void ple_history_prompt(__global const float *N, __global const float *v,
                                      __global const float *gates, __global const float *w,
                                      __global const float *hist, ulong slot_stride,
                                      __global const PromptPlan *runs, __global float *R) {
  uint ch = get_global_id(0), t = get_group_id(1);
  RUN_OF_ROW(t)
  const ulong r0 = pp->row0;
  N += r0 * Q_HC_DIM;
  v += r0 * Q_EMBD;
  gates += r0 * Q_HC;
  R += r0 * Q_HC_DIM;
  uint pos = pp->pos0 + t;
  __global const float *h = hist + pp->slot * slot_stride;
  float nv[Q_GDN_CONV];
  for (uint j = 0; j < Q_GDN_HIST; j++) {
    uint d = Q_PLE_DIL * (Q_GDN_HIST - j);
    nv[j] = t >= d ? N[(ulong)(t - d) * Q_HC_DIM + ch] : h[((pos + Q_PLE_HIST - d) % Q_PLE_HIST) * Q_HC_DIM + ch];
  }
  nv[Q_GDN_HIST] = N[(ulong)t * Q_HC_DIM + ch];
  __global const float *k = w + ch * Q_GDN_CONV;
  float acc = k[0] * nv[0];
  for (uint j = 1; j < Q_GDN_CONV; j++) acc += k[j] * nv[j];
  R[(ulong)t * Q_HC_DIM + ch] += gates[t * Q_HC + ch / Q_EMBD] * v[(ulong)t * Q_EMBD + ch % Q_EMBD] + silu(acc);
}
