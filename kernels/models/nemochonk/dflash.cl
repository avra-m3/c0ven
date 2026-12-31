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

#include "dflash_passes.cl"
