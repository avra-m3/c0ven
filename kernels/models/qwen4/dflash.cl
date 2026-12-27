// DFlash 2 block drafting for Qwen4-35B-A3B.
#include "builtins.h"
#include "layout.h"
#include "step.h"

#include "dflash_ops.h"

// Copy eight BF16 channels per lane as one aligned sub-group block. A feature is the mixed attention
// input of the layer following target k, already in BF16 for the projections.
#if Q_EMBD % DF_FEAT_TILE || DF_FEAT_TILE != 64 * 8
#error "feature copies take whole work-groups of 64 lanes, eight channels each"
#endif
static inline void df_copy_feat(__global const ushort *x, __global ushort *out) {
  const uint i = get_group_id(0) * DF_FEAT_TILE + sg_id() * SG_SIZE * 8;
  sg_write_us8(out + i, sg_read_us8(x + i));
}

REQD_SG __kernel void df_feat(__global const ushort *x, uint k, __global const StepPlan *plan, __global ushort *out, uint stride) {
  const uint r = get_group_id(1);
  if (r < plan->nrows)
    df_copy_feat(x + (ulong)r * Q_EMBD, out + (ulong)r * stride + k * Q_EMBD);
}

// Concatenate the reachable suffixes in run order, skipping empty ones.
REQD_SG __kernel void p_df_feat(__global const ushort *x, __global const PromptPlan *runs, uint k,
                                __global const PromptPlan *packed,
                                __global ushort *out, uint stride) {
  const uint z = get_group_id(2), j = get_group_id(1);
  const uint n = runs[z].n, m = packed[z].n;
  if (j >= m) return;
  const uint t = runs[z].row0 + n - m + j;
  df_copy_feat(x + (ulong)t * Q_EMBD, out + ((ulong)packed[z].row0 + j) * stride + k * Q_EMBD);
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
