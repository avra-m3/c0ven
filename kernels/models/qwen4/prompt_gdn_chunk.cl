// FP32 block form of the Qwen4 prompt recurrence. A block never crosses a sequence boundary.
#include "builtins.h"
#include "layout.h"

#define B Q_GDN_CHUNK
#define C Q_GDN_COLS
#define PANEL 8
#define STRIDE Q_GDN_COEFS

// Row t holds exp(sum(g[j+1:t])) times k_t.k_j and q_t.k_j for j <= t (inclusive upper endpoint).
// The last two entries decay the incoming state through t and this update through the end of the block.
REQD_SG __kernel void p_gdn_gram(__global const float *u, uint nch, __global const float *gb,
                                uint nkh, uint nvh, __global const PromptPlan *runs, uint nruns,
                                __global float *coef) {
  const uint h = get_group_id(0), t = get_group_id(1), lane = sg_lane(), sg = sg_id();
  uint r = 0;
  while (r < nruns && t >= runs[r].row0 + runs[r].n) r++;
  if (r == nruns || t < runs[r].row0) return;
  const uint pos = (t - runs[r].row0) % B, first = t - pos;
  const uint len = min((uint)B, runs[r].n - (first - runs[r].row0)), kh = h % nkh;
  __local float decay[B];
  __global float *row = coef + (ulong)t * nch + h * STRIDE;
  __global const float *g = gb + (ulong)first * 2 * nvh + h;
  const uint lid = get_local_id(0);
  if (lid <= pos) {
    float logd = 0.0f;
    for (uint k = lid + 1; k <= pos; k++) logd += g[k * 2 * nvh];
    decay[lid] = exp(logd);
    if (lid == 0) row[2 * B] = exp(logd + g[0]);
  }
  if (lid == 0) {
    float logd = 0.0f;
    for (uint k = pos + 1; k < len; k++) logd += g[k * 2 * nvh];
    row[2 * B + 1] = exp(logd);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const float *q = u + (ulong)t * nch + kh * Q_GDN_D;
  __global const float *k = q + nkh * Q_GDN_D;
  for (uint j = sg; j <= pos; j += get_num_sub_groups()) {
    __global const float *prev = u + (ulong)(first + j) * nch + (nkh + kh) * Q_GDN_D;
    float qq = 0.0f, kk = 0.0f;
    for (uint d = lane; d < Q_GDN_D; d += SG_SIZE) {
      const float a = prev[d];
      qq += q[d] * a;
      kk += k[d] * a;
    }
    qq = sg_sum(qq);
    kk = sg_sum(kk);
    if (lane == 0) {
      row[j] = kk * decay[j];
      row[B + j] = qq * decay[j];
    }
  }
}

// S_t = decay_t S_prev + k_t delta_t. Relative to the incoming S, the k projections form a
// unit lower triangular system for delta. The q projections and outgoing S then use all deltas in parallel.
REQD_SG __kernel void p_gdn_chunk(__global const float *u, uint nch, __global const float *gb,
                                 __global const float *coef, __global float *S, ulong slot_stride,
                                 uint nkh, uint nvh, __global const PromptPlan *runs, __global float *raw) {
  __global const PromptPlan *run = runs + get_group_id(2);
  if (!run->n) return;
  const uint h = get_group_id(0), kh = h % nkh, col = get_local_id(0) % C;
  const uint c = get_group_id(1) * C + col, panel = get_local_id(0) / C;
  __local float state[Q_GDN_D][C], delta[B][C];
  __global float *sc = S + run->slot * slot_stride + ((ulong)h * Q_GDN_D + c) * Q_GDN_D;
  for (uint d = panel; d < Q_GDN_D; d += B / PANEL) state[d][col] = sc[d];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint t = 0; t < run->n; t += B) {
    const uint n = min((uint)B, run->n - t), first = run->row0 + t;
    const uint lo = panel * PANEL, valid = min((uint)PANEL, n - min(lo, n));
    __global const float *q = u + (ulong)first * nch + kh * Q_GDN_D;
    __global const float *k = q + nkh * Q_GDN_D;
    __global const float *v = u + (ulong)first * nch + (2 * nkh + h) * Q_GDN_D + c;
    __global const float *a = coef + (ulong)first * nch + h * STRIDE;
    float rhs[PANEL], output[PANEL], beta[PANEL];
    for (uint i = 0; i < valid; i++) {
      const uint ti = lo + i;
      float sk = 0.0f, sq = 0.0f;
      for (uint d = 0; d < Q_GDN_D; d++) {
        const float s = state[d][col];
        sk += s * k[ti * nch + d];
        sq += s * q[ti * nch + d];
      }
      const float decay = a[ti * nch + 2 * B];
      beta[i] = gb[(ulong)(first + ti) * 2 * nvh + nvh + h];
      rhs[i] = beta[i] * (v[ti * nch] - decay * sk);
      output[i] = decay * sq;
    }
    // Solve a diagonal panel, then apply it to every unfinished row panel and value column.
    for (uint p = 0; p * PANEL < n; p++) {
      const uint j0 = p * PANEL;
      if (panel == p) {
        for (uint i = 0; i < valid; i++) {
          float sum = 0.0f;
          for (uint j = 0; j < i; j++) sum += a[(lo + i) * nch + j0 + j] * delta[j0 + j][col];
          delta[j0 + i][col] = rhs[i] - beta[i] * sum;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (panel > p) {
        for (uint i = 0; i < valid; i++) {
          float sum = 0.0f;
          for (uint j = 0; j < PANEL; j++) sum += a[(lo + i) * nch + j0 + j] * delta[j0 + j][col];
          rhs[i] -= beta[i] * sum;
        }
      }
    }
    for (uint i = 0; i < valid; i++) {
      const uint ti = lo + i;
      for (uint j = 0; j <= ti; j++) output[i] += a[ti * nch + B + j] * delta[j][col];
      raw[((ulong)(first + ti) * nvh + h) * Q_GDN_D + c] = output[i] * rsqrt((float)Q_GDN_D);
    }
    for (uint d = panel; d < Q_GDN_D; d += B / PANEL) {
      float s = a[(n - 1) * nch + 2 * B] * state[d][col];
      for (uint j = 0; j < n; j++) s += (a[j * nch + 2 * B + 1] * k[j * nch + d]) * delta[j][col];
      state[d][col] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (uint d = panel; d < Q_GDN_D; d += B / PANEL) sc[d] = state[d][col];
}
