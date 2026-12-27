// Paged decode attention over chosen cells, split across work-groups and merged in order.
// The includer defines ATT_D (head width), ATT_HEADS (query heads), ATT_KV (KV heads), ATT_CELLS (row stride),
// ATT_SCALE (attention score scale) and ATT_SPLIT (cells per split).
#ifndef KERNELS_SHARED_ATTENTION_DECODE_H
#define KERNELS_SHARED_ATTENTION_DECODE_H

#include "attn_merge.h"
#include "builtins.h"
#include "math.h"
#include "plan.h"
#include "step.h"

#ifndef ATT_D
#error "define ATT_D before including kernels/shared/attention_decode.h"
#endif
#ifndef ATT_HEADS
#error "define ATT_HEADS before including kernels/shared/attention_decode.h"
#endif
#ifndef ATT_KV
#error "define ATT_KV before including kernels/shared/attention_decode.h"
#endif
#ifndef ATT_CELLS
#error "define ATT_CELLS before including kernels/shared/attention_decode.h"
#endif
#ifndef ATT_SCALE
#error "define ATT_SCALE before including kernels/shared/attention_decode.h"
#endif
#ifndef ATT_SPLIT
#error "define ATT_SPLIT before including kernels/shared/attention_decode.h"
#endif

#define ATT_SPLITS ((ATT_CELLS + ATT_SPLIT - 1) / ATT_SPLIT)
#define ATT_PART (ATT_D + 2)
#define ATT_GQA (ATT_HEADS / ATT_KV)

// Work-group (KV head, row, split) takes cells [s * ATT_SPLIT, +ATT_SPLIT), found through the page table pt, for the
// ATT_GQA query heads of that KV head, loading K and V once for all of them, and writes each head's unnormalised
// output, max and sum into part (ATT_PART floats a head and split); attn_merge_impl combines the splits in order.
__attribute__((always_inline)) static inline void attn_split_impl(
    __global const float *Q, __global const uchar *kc, __global const uchar *vc, __global const uint *pt, uint npp,
    uint nq, uint nkv, __global const uint *cells_all, __global const uint *ncells,
    __global const StepPlan *plan, __global float *part, __global const uint *where,
    __local float (*q)[ATT_D], __local float (*p)[ATT_SPLIT], __local uint *cl) {
  uint c = get_group_id(0), r = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint n = ncells[r], i0 = s * ATT_SPLIT;
  if (i0 >= n) return;
  uint m = min((uint)ATT_SPLIT, n - i0);
  for (uint h = 0; h < ATT_GQA; h++)
    q[h][(d & 15u) * 16u + (d >> 4)] = Q[((ulong)r * nq + c * ATT_GQA + h) * 2 * ATT_D + d];
  __global const uint *cells = cells_all + (ulong)r * ATT_CELLS + i0;
  if (d < m) {
    const uint pos = cells[d], page = kv_page(pt, npp, plan->rows[r].slot, pos);
    cl[d] = (uint)kv_cell(where ? where[page] : page, pos);  // streamed: the page's resident copy (kvs_claim)
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const uchar *K = kc + c * KV_HEAD_BYTES;
  __global const uchar *V = vc + c * KV_HEAD_BYTES;
  ulong cell_bytes = (ulong)nkv * KV_HEAD_BYTES;
  uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  for (uint i = sg; i < m; i += nsg) {
    // Lane l holds values 16l .. 16l+15: half of block l/2.
    __global const uchar *blk = K + cl[i] * cell_bytes + (lane / 2) * Q8_BLOCK;
    float db = vload_half(0, (__global const half *)blk);
    char16 v = vload16(0, (__global const char *)(blk + 2 + 16 * (lane % 2)));
    float kv[16] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7, v.s8, v.s9, v.sa, v.sb, v.sc, v.sd, v.se, v.sf};
    for (uint h = 0; h < ATT_GQA; h++) {
      float part_ = 0.0f;
      __attribute__((opencl_unroll_hint)) for (uint t = 0; t < 16; t++) part_ += q[h][t * 16u + lane] * kv[t];
      float dot = sub_group_reduce_add(db * part_);
      if (lane == 0) p[h][i] = dot * ATT_SCALE;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global float *po = part + (((ulong)r * nq + c * ATT_GQA) * ATT_SPLITS + s) * ATT_PART;
  if (sg < ATT_GQA) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[sg][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = exp(p[sg][i] - mx);
      p[sg][i] = e;
      sum += e;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) {
      po[(ulong)sg * ATT_SPLITS * ATT_PART + ATT_D] = mx;
      po[(ulong)sg * ATT_SPLITS * ATT_PART + ATT_D + 1] = sum;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const uchar *vb = V + (d / 32) * Q8_BLOCK;
  float acc[ATT_GQA];
  for (uint h = 0; h < ATT_GQA; h++) acc[h] = 0.0f;
  // Eight cells' loads issued together, then summed in order.
  uint i = 0;
  for (; i + 8 <= m; i += 8) {
    float v[8];
    for (uint j = 0; j < 8; j++) {
      __global const uchar *b = vb + cl[i + j] * cell_bytes;
      v[j] = vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
    }
    for (uint j = 0; j < 8; j++)
      for (uint h = 0; h < ATT_GQA; h++) acc[h] += p[h][i + j] * v[j];
  }
  for (; i < m; i++) {
    __global const uchar *b = vb + cl[i] * cell_bytes;
    float v = vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
    for (uint h = 0; h < ATT_GQA; h++) acc[h] += p[h][i] * v;
  }
  for (uint h = 0; h < ATT_GQA; h++) po[(ulong)h * ATT_SPLITS * ATT_PART + d] = acc[h];
}

// The splits combined in order, then the output gate; unless oa is null, the rows also go to oa as a8 (a8.h; rows nq
// 256 + nq 32 bytes apart).
__attribute__((always_inline)) static inline void attn_merge_impl(__global const float *Q, uint nq,
                                                                   __global const uint *ncells,
                                                                   __global const StepPlan *plan,
                                                                   __global const float *part,
                                                                   __global float *out, __global uchar *oa,
                                                                   __local float *os) {
  uint lh = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint ns = (ncells[r] + ATT_SPLIT - 1) / ATT_SPLIT;
  __global const float *pt = part + ((ulong)r * nq + lh) * ATT_SPLITS * ATT_PART;
  const float v = attn_merge_splits(pt, ns, ATT_PART, ATT_D, d, 0.0f, false, false);
  float gate = Q[((ulong)r * nq + lh) * 2 * ATT_D + ATT_D + d];
  const float y = v * sigmoid(gate);
  out[((ulong)r * nq + lh) * ATT_D + d] = y;
  if (!oa) return;
  os[d] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint K = nq * ATT_D, i = sg_id();
  if (i < ATT_D / 32) a8_store(vload2(sg_lane(), os + 32 * i), oa + (ulong)r * (K + K / 8), K, lh * 8 + i);
}

#endif
