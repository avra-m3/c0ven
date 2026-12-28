// Nano readout taps, sharded embedding and BF16 output projection for DFlash 2.
#include "dflash_shape.h"
#include "dflash_ops.h"

// Only confirmed target rows may enter the ring. row0 selects the source in the latest target pass.
REQD_SG __kernel void df_gather(__global const ushort *captured, __global const DraftPlan *plan,
                               __global ushort *feat) {
  const uint r = get_group_id(1);
  if (r >= plan->nrows) return;
  const uint i = get_group_id(0) * 512 + sg_id() * SG_SIZE * 8;
  sg_write_us8(feat + (ulong)r * DF_FEAT + i, sg_read_us8(captured + (ulong)plan->rows[r].row0 * DF_FEAT + i));
}

__kernel void df_embed(__global const ushort *table, __global const uint *ids, __global const DraftPlan *plan,
                       uint width, uint base, __global float *out) {
  const uint r = get_group_id(1), i = get_global_id(0);
  if (r >= plan->nrows) return;
  out[(ulong)r * DF_EMBD + base + i] = bf16_to_f32(table[(ulong)ids[r] * width + i]);
}

__kernel void df_pack_head(__global const float *x, __global const DraftPlan *plan, __global ushort *out) {
  const uint r = get_group_id(1), i = r * DF_EMBD + get_global_id(0);
  if (r < plan->nhead) out[i] = f32_to_bf16(x[i]);
}

__kernel void df_norm(__global const float *x, __global const float *w, __global const uint *nrows,
                      __global float *out, __global ushort *outb) {
  __local float red[64];
  df_norm_impl(x, w, nrows, out, outb, red);
}

__kernel void df_norm_head(__global const float *x, __global const float *w, __global const DraftPlan *plan,
                           __global float *out) {
  __local float red[64];
  df_norm_head_impl(x, w, plan, out, red);
}

__kernel void df_conv(__global const float *x, __global const float *dyn, __global const float *base,
                      __global const DraftPlan *plan, __global float *out, __global ushort *outb) {
  df_conv_impl(x, dyn, base, plan, out, outb);
}

__kernel void df_finish(__global const float *P, uint ncards, __global const float *dyn, __global const float *base,
                        __global const DraftPlan *plan, __global float *h) {
  df_finish_impl(P, ncards, dyn, base, plan, h);
}

__kernel void df_prep(__global const float *Q, __global const float *K, __global const float *V, uint ld,
                      __global float *Qout, __global const float *qn, __global const float *kn, uint nq, uint nkv,
                      __global half *rk, __global half *rv, __global const DraftPlan *plan,
                      __global const PromptPlan *packed) {
  __local float x[DF_D], red[64];
  df_prep_impl(Q, K, V, ld, Qout, qn, kn, nq, nkv, rk, rv, plan, packed, x, red);
}

REQD_SG __kernel void df_attn(__global const float *Q, __global const half *rk, __global const half *rv, uint nq,
                              uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  df_attn_impl(Q, rk, rv, nq, nkv, plan, part, q, p);
}

__kernel void df_merge(uint nq, __global const DraftPlan *plan, __global const float *part, __global float *out,
                       __global ushort *outb) {
  df_merge_impl(nq, plan, part, out, outb);
}

__kernel void df_swiglu(__global const float *gu, uint n, __global const DraftPlan *plan, __global ushort *outb) {
  df_swiglu_impl(gu, n, plan, outb);
}
