// DeltaNet convolution and SiLU. The caller selects the width for Q/K normalization.
#pragma once

#include "math.h"
#include "plan.h"

// Match the prompt kernel's 32-lane sums when normalizing the Q and K heads.
// In a window wm holds the inputs for commit. Otherwise each row updates the ring in place.
static inline void gdn_conv_step(__global const float *m, __global const float *w, __global float *state,
                                 ulong slot_stride, uint nch, uint nqk, __global const StepPlan *plan,
                                 __global float *u, __global float *wm, __local float red[64]) {
  const uint ch = get_global_id(0);
  const bool norm = get_group_id(0) < nqk;
  __global const float *k = w + ch * Q_GDN_CONV;
  const bool window = plan->window != 0;
  for (uint r = 0; r < plan->nrows; r++) {
    uint pos = plan->rows[r].pos;
    __global float *st = state + plan->rows[r].slot * slot_stride;
    float mv[Q_GDN_HIST];
    for (uint d = 1; d <= Q_GDN_HIST; d++)
      mv[Q_GDN_HIST - d] = window && r >= d && plan->rows[r - d].slot == plan->rows[r].slot
                               ? m[(ulong)(r - d) * nch + ch]
                               : st[((pos + Q_GDN_HIST - d) % Q_GDN_HIST) * nch + ch];
    float mt = m[(ulong)r * nch + ch];
    float acc = k[0] * mv[0];
    for (uint j = 1; j < Q_GDN_HIST; j++) acc += k[j] * mv[j];
    acc += k[Q_GDN_HIST] * mt;
    float v = silu(acc);
    if (norm) v = v * rsqrt(wg_sum(v * v, red) + Q_EPS);
    u[(ulong)r * nch + ch] = v;
    if (window)
      wm[(ulong)r * nch + ch] = mt;
    else
      st[(pos % Q_GDN_HIST) * nch + ch] = mt;
  }
}

static inline void gdn_conv_prompt(__global const float *m, __global const float *w, __global const float *state,
                                   ulong slot_stride, uint nch, __global const PromptPlan *runs,
                                   __global float *u) {
  uint ch = get_global_id(0), t = get_group_id(1);
  RUN_OF_ROW(t)
  m += (ulong)pp->row0 * nch;
  u += (ulong)pp->row0 * nch;
  if (ch >= nch) return;
  uint pos = pp->pos0 + t;
  __global const float *st = state + pp->slot * slot_stride;
  float mv[Q_GDN_CONV];
  for (uint d = 1; d <= Q_GDN_HIST; d++)
    mv[Q_GDN_HIST - d] = t >= d ? m[(ulong)(t - d) * nch + ch] : st[((pos + Q_GDN_HIST - d) % Q_GDN_HIST) * nch + ch];
  mv[Q_GDN_HIST] = m[(ulong)t * nch + ch];
  __global const float *k = w + ch * Q_GDN_CONV;
  float acc = k[0] * mv[0];
  for (uint j = 1; j < Q_GDN_CONV; j++) acc += k[j] * mv[j];
  u[(ulong)t * nch + ch] = silu(acc);
}
