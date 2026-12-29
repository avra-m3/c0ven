// Rotary query, key and indexer operations for one decode step.
#pragma once

#include "qwen-family/cache_q8.h"
#include "qwen-family/rotary.h"
#include "math.h"
#include "plan.h"

static inline void attn_prep_impl(__global float *Q, __global const float *K, __global const float *V,
                                  __global const float *qn, __global const float *kn, uint nq, uint nkv,
                                  __global uchar *kc, __global uchar *vc, __global const uint *pt, uint npp,
                                  __global const StepPlan *plan, __global const SlotRope *sr, __global uchar *kh,
                                  __global uchar *vh, __global const uint *where, float fs, uint yl, uint yh,
                                  bool staged, __local float *x, __local float *y, __local float *red) {
  uint g = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint pos = plan->rows[r].pos;
  bool is_q = g < nq;
  __global float *q = Q + (ulong)r * nq * 2 * Q_ATT_D;
  float v = is_q ? q[g * 2 * Q_ATT_D + d] : K[((ulong)r * nkv + g - nq) * Q_ATT_D + d];
  float ss = wg_sum(v * v, red);
  x[d] = v * rsqrt(ss / (float)Q_ATT_D + Q_EPS) * (is_q ? qn[d] : kn[d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float rv = rope(x, d, pos - sr[plan->rows[r].slot].delta, fs, yl, yh);
  if (is_q) {
    q[g * 2 * Q_ATT_D + d] = rv;
    return;
  }
  uint c = g - nq;
  const uint page = kv_page(pt, npp, plan->rows[r].slot, pos);
  ulong cell = staged ? ((ulong)r * nkv + c) * KV_HEAD_BYTES : (kv_cell(page, pos) * nkv + c) * KV_HEAD_BYTES;
  // Streamed (kh given): the host copy holds every page (or staging when staged), and the resident copy is kept the
  // same where the page has one (kvs_claim).
  const uint rs = kh ? where[page] : KV_NO_PAGE;
  ulong rcell = rs != KV_NO_PAGE ? (kv_cell(rs, pos) * nkv + c) * KV_HEAD_BYTES : 0;
  __global uchar *k1 = (kh ? kh : kc) + cell, *v1 = (vh ? vh : vc) + cell;
  y[d] = rv;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d < Q_ATT_D / 32) {
    q8_0_store(y + 32 * d, k1 + d * Q8_BLOCK);
    if (rs != KV_NO_PAGE) q8_0_store(y + 32 * d, kc + rcell + d * Q8_BLOCK);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  y[d] = V[((ulong)r * nkv + c) * Q_ATT_D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d < Q_ATT_D / 32) {
    q8_0_store(y + 32 * d, v1 + d * Q8_BLOCK);
    if (rs != KV_NO_PAGE) q8_0_store(y + 32 * d, vc + rcell + d * Q8_BLOCK);
  }
}

static inline void decode_index_key(__global float *iq, __global const float *qn, __global uchar *raw,
                                    __global const uint *pt, uint npp, __global const StepPlan *plan,
                                    __global const SlotRope *sr, uint c, uint C, float fs, uint yl, uint yh,
                                    __local float x[Q_IDX_D], __local float red[64]) {
  uint g = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint pos = plan->rows[r].pos, b = pos / Q_IDX_BLOCK;
  __global float *row = iq + (ulong)r * (Q_IDX_H + 1) * Q_IDX_D;
  if (g < Q_IDX_H) {
    float v = row[g * Q_IDX_D + d];
    float ss = wg_sum(v * v, red);
    x[d] = v * rsqrt(ss / (float)Q_IDX_D + Q_EPS) * qn[d];
    barrier(CLK_LOCAL_MEM_FENCE);
    row[g * Q_IDX_D + d] = rope(x, d, pos - sr[plan->rows[r].slot].delta, fs, yl, yh);
    return;
  }
  if (b % C != c) return;
  x[d] = row[Q_IDX_H * Q_IDX_D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  ulong lp = kv_cell(kv_page(pt, npp, plan->rows[r].slot, pos) / C, pos);
  if (d < Q_IDX_D / 32) q8_0_store(x + 32 * d, raw + lp * IDX_KEY_BYTES + d * Q8_BLOCK);
}

static inline void decode_index_pool(__global const uchar *raw, __global const uint *pt, uint npp,
                                     __global const float *kn, __global float *pooled,
                                     __global const StepPlan *plan, __global const SlotRope *sr, uint c, uint C,
                                     float fs, uint yl, uint yh, __local float blk[Q_IDX_D],
                                     __local float red[64]) {
  uint r = get_group_id(0), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint pos = plan->rows[r].pos, slot = plan->rows[r].slot;
  uint b = pos / Q_IDX_BLOCK;
  if (pos % Q_IDX_BLOCK != Q_IDX_BLOCK - 1 || b % C != c) return;
  const uint lpage = kv_page(pt, npp, slot, pos) / C;
  __global const uchar *rk = raw + kv_cell(lpage, 0) * IDX_KEY_BYTES;
  float mean = 0.0f;
  for (uint t = 0; t < Q_IDX_BLOCK; t++) mean += q8_0_load(rk + (ulong)t * IDX_KEY_BYTES, d);
  mean *= 1.0f / Q_IDX_BLOCK;
  float ss = wg_sum(mean * mean, red);
  blk[d] = mean * rsqrt(ss / (float)Q_IDX_D + Q_EPS) * kn[d];
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const SlotRope *s = sr + slot;
  uint b0 = Q_IDX_BLOCK * b, t = b0 - s->delta, h = t, w = t;
  if (b0 == s->blk) t = s->t, h = s->h, w = s->w;
  pooled[(ulong)lpage * Q_IDX_D + d] = rope3(blk, d, t, h, w, fs, yl, yh);
}
