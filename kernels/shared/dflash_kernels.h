// Shared DFlash 2 drafter kernels included by every model's dflash.cl after its feature taps.
#ifndef KERNELS_SHARED_DFLASH_KERNELS_H
#define KERNELS_SHARED_DFLASH_KERNELS_H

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

#endif
