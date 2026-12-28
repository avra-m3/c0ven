// Nano readout taps, sharded embedding and BF16 output projection for DFlash 2.
#include "dflash_ops.h"

// Only confirmed target rows may enter the ring. row0 selects the source in the latest target pass.
REQD_SG __kernel void df_gather(__global const ushort *captured, __global const DraftPlan *plan,
                               __global ushort *feat) {
  const uint r = get_group_id(1), stride = get_num_groups(0) * 512;
  if (r >= plan->nrows) return;
  const uint i = get_group_id(0) * 512 + sg_id() * SG_SIZE * 8;
  sg_write_us8(feat + (ulong)r * stride + i, sg_read_us8(captured + (ulong)plan->rows[r].row0 * stride + i));
}

__kernel void df_embed(__global const ushort *table, __global const uint *ids, __global const DraftPlan *plan,
                       uint width, uint base, __global float *out, uint embd) {
  const uint r = get_group_id(1), i = get_global_id(0);
  if (r >= plan->nrows) return;
  out[(ulong)r * embd + base + i] = bf16_to_f32(table[(ulong)ids[r] * width + i]);
}

__kernel void df_pack_head(__global const float *x, __global const DraftPlan *plan, __global ushort *out) {
  const uint r = get_group_id(1), i = r * get_global_size(0) + get_global_id(0);
  if (r < plan->nhead) out[i] = f32_to_bf16(x[i]);
}

// Token IDs are global; each card owns consecutive rows of the target head.
__kernel void df_indexed_head(__global const ushort *w, __global const uint *ids, uint first, uint dim,
                              __global const ushort *x, __global const uint *n, __global float *out, uint stride) {
  const uint i = get_group_id(0), r = get_group_id(1);
  if (r >= *n) return;
  w += (ulong)(ids[i] - first) * dim;
  x += r * dim;
  float sum = 0;
  for (uint j = get_local_id(0); j < dim; j += get_local_size(0))
    sum = fma(bf16_to_f32(x[j]), bf16_to_f32(w[j]), sum);
  sum = work_group_reduce_add(sum);
  if (!get_local_id(0)) out[r * stride + i] = sum;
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
