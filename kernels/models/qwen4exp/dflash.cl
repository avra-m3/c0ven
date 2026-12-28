// The DFlash 2 drafter's kernels (core/models/qwen4exp/dflash.cpp): the main model's features, the norms, the
// block's convolutions, attention over a slot's ring and the MLP's gate. Rows follow a DraftPlan; grids are recorded
// for a width and return past plan->nrows. Each card holds nq query heads and nkv KV heads (docs/DESIGN.md, section 5).
#include "builtins.h"
#include "layout.h"
#include "step.h"
#define DF_RING_FP32
#include "dflash_ops.h"

// Row r's features from the residual's streams after one of the tapped layers (k): their mean, as bf16, into
// out[r][k * Q_EMBD ..]. The decode step's rows. Groups (Q_EMBD / 64, width), 64.
__kernel void df_feat(__global const float *R, uint k, __global const StepPlan *plan, __global ushort *out, uint stride) {
  uint i = get_global_id(0), r = get_group_id(1);
  if (r >= plan->nrows) return;
  __global const float *x = R + (ulong)r * Q_HC_DIM + i;
  float m = x[0];
  for (uint s = 1; s < Q_HC; s++) m += x[s * Q_EMBD];
  m *= Q_HC_MEAN;
  out[(ulong)r * stride + k * Q_EMBD + i] = f32_to_bf16(m);
}

// The same for a prompt run's last rows (at most STEP_MAX_RUN), row j of them into out[j]: only the rows r0 .. r1 - 1
// of the chunk, which this card holds. Groups (Q_EMBD / 64, STEP_MAX_RUN), 64.
__kernel void p_df_feat(__global const float *R, __global const PromptPlan *runs, uint k, uint r0, uint r1,
                        __global ushort *out_all, uint stride) {
  // One launch for all the chunk's runs: run z's rows into out_all + z STEP_MAX_RUN stride.
  __global const PromptPlan *pp = runs + get_group_id(2);
  __global ushort *out = out_all + (ulong)get_group_id(2) * STEP_MAX_RUN * stride;
  const uint n = pp->n, m = min(n, (uint)STEP_MAX_RUN), j = get_group_id(1), i = get_global_id(0);
  if (j >= m) return;
  const uint t = pp->row0 + n - m + j;
  if (t < r0 || t >= r1) return;
  __global const float *x = R + (ulong)t * Q_HC_DIM + i;
  float v = x[0];
  for (uint s = 1; s < Q_HC; s++) v += x[s * Q_EMBD];
  v *= Q_HC_MEAN;
  out[(ulong)j * stride + k * Q_EMBD + i] = f32_to_bf16(v);
}

__kernel void df_norm(__global const float *x, __global const float *w, __global const uint *nrows,
                      __global float *out, __global ushort *outb, uint embd, float eps) {
  __local float red[64];
  df_norm_impl(x, w, nrows, out, outb, embd, eps, red);
}

__kernel void df_norm_head(__global const float *x, __global const float *w, __global const DraftPlan *plan,
                           __global float *out, uint embd, float eps) {
  __local float red[64];
  df_norm_head_impl(x, w, plan, out, embd, eps, red);
}

__kernel void df_conv(__global const float *x, __global const float *dyn, __global const float *base,
                      __global const DraftPlan *plan, __global float *out, __global ushort *outb, uint group) {
  df_conv_impl(x, dyn, base, plan, out, outb, group);
}

__kernel void df_finish(__global const float *P, uint ncards, __global const float *dyn, __global const float *base,
                        __global const DraftPlan *plan, __global float *h, uint group) {
  df_finish_impl(P, ncards, dyn, base, plan, h, group);
}

__kernel void df_prep(__global const float *Q, __global const float *K, __global const float *V, uint ld,
                      __global float *Qout, __global const float *qn, __global const float *kn, uint nq, uint nkv,
                      __global DfRing *rk, __global DfRing *rv, __global const DraftPlan *plan,
                      __global const PromptPlan *packed, uint ring, float base, float eps) {
  __local float x[DRAFT_MAX_HEAD_DIM], red[64];
  df_prep_impl(Q, K, V, ld, Qout, qn, kn, nq, nkv, rk, rv, plan, packed, ring, base, eps, x, red);
}

REQD_SG __kernel void df_attn(__global const float *Q, __global const DfRing *rk, __global const DfRing *rv, uint nq,
                              uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DRAFT_MAX_HEAD_DIM], p[DF_PAIRS][DRAFT_MAX_HEAD_DIM / 2];
  df_attn_impl(Q, rk, rv, nq, nkv, plan, part, q, p);
}

__kernel void df_merge(uint nq, __global const DraftPlan *plan, __global const float *part, __global float *out,
                       __global ushort *outb, uint splits) {
  df_merge_impl(nq, plan, part, out, outb, splits);
}

__kernel void df_swiglu(__global const float *gu, uint n, __global const DraftPlan *plan, __global ushort *outb) {
  df_swiglu_impl(gu, n, plan, outb);
}
