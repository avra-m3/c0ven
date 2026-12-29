// Rotary query, key and indexer operations for prompt runs.
#pragma once

#include "qwen-family/cache_q8.h"
#include "qwen-family/rotary.h"
#include "math.h"
#include "plan.h"

// The first entry is the start of the block containing the run's first cell.
static inline uint pos_entry(__global const PromptPlan *pp, uint t) { return pp->pos0 % Q_IDX_BLOCK + t; }

// Groups below nq rotate queries in place and store scaled FP16 copies in qt[t][d][slot].
// The other groups fill the paged Q8 cache or stage the new heads for a host copy.
static inline void prepare_prompt_heads(__global float *Q, __global const float *K, __global const float *V,
                                        __global const float *qn, __global const float *kn, uint nq, uint nkv,
                                        __global uchar *kc, __global uchar *vc, __global const uint *pt, uint npp,
                                        __global const PromptPlan *runs, __global const uint *ppos_all,
                                        uint pstride, __global half *qt, uint hp, __global uchar *kh,
                                        __global uchar *vh, __global const uint *where, float fs, uint yl, uint yh,
                                        __local float x[Q_ATT_D], __local float y[Q_ATT_D], __local float red[64],
                                        __local uint4 blk[KV_HEAD_BYTES / 16]) {
  uint g = get_group_id(0), t = get_group_id(1), d = get_local_id(0);
  RUN_OF_ROW(t)
  __global const uint *ppos = ppos_all + (ulong)ri * pstride;
  const ulong r0 = pp->row0;
  Q += r0 * nq * 2 * Q_ATT_D;
  K += r0 * nkv * Q_ATT_D;
  V += r0 * nkv * Q_ATT_D;
  qt += r0 * Q_ATT_D * hp;
  uint pos = pp->pos0 + t;
  bool is_q = g < nq;
  __global float *q = Q + (ulong)t * nq * 2 * Q_ATT_D;
  float v = is_q ? q[g * 2 * Q_ATT_D + d] : K[((ulong)t * nkv + g - nq) * Q_ATT_D + d];
  float ss = wg_sum(v * v, red);
  x[d] = v * rsqrt(ss / (float)Q_ATT_D + Q_EPS) * (is_q ? qn[d] : kn[d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float r = rope_at(x, d, ppos, pos_entry(pp, t), fs, yl, yh);
  if (is_q) {
    q[g * 2 * Q_ATT_D + d] = r;
    const uint slot = g / (Q_ATT_H / Q_ATT_KV) * Q_ATT_SLOTS + g % (Q_ATT_H / Q_ATT_KV);
    qt[((ulong)t * Q_ATT_D + d) * hp + slot] = convert_half(r * Q_ATT_SCALE);
    return;
  }
  uint c = g - nq;
  const uint page = kv_page(pt, npp, pp->slot, pos);
  ulong cell = (kv_cell(page, pos) * nkv + c) * KV_HEAD_BYTES;
  // Streamed (kh given): kh and vh are the chunk's staging, [row][nkv] (p_kv_flush copies it to the host copy), and
  // the resident copy is written where the page has one (layer.cl, kvs_claim).
  const uint rs = kh ? where[page] : KV_NO_PAGE;
  ulong rcell = rs != KV_NO_PAGE ? (kv_cell(rs, pos) * nkv + c) * KV_HEAD_BYTES : 0;
  if (kh) cell = ((r0 + t) * nkv + c) * KV_HEAD_BYTES;
  __global uchar *k1 = (kh ? kh : kc) + cell, *v1 = (kh ? vh : vc) + cell;
  y[d] = r;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (kh) {
    q8_0_store_head(y, blk, k1, d);
    if (rs != KV_NO_PAGE && d < KV_HEAD_BYTES / 16) ((__global uint4 *)(kc + rcell))[d] = blk[d];
  } else if (d < Q_ATT_D / 32) {
    q8_0_store(y + 32 * d, k1 + d * Q8_BLOCK);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  y[d] = V[((ulong)t * nkv + c) * Q_ATT_D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (kh) {
    q8_0_store_head(y, blk, v1, d);
    if (rs != KV_NO_PAGE && d < KV_HEAD_BYTES / 16) ((__global uint4 *)(vc + rcell))[d] = blk[d];
  } else if (d < Q_ATT_D / 32) {
    q8_0_store(y + 32 * d, v1 + d * Q8_BLOCK);
  }
}

// Flush 16 rows at once, with consecutive lanes writing consecutive 16-byte words to host pages.
static inline void flush_prompt_kv(__global const uint4 *sk, __global const uint4 *sv, __global uchar *hk,
                                   __global uchar *hv, __global const uint *pt, uint npp, uint nkv,
                                   __global const PromptPlan *runs) {
  const uint W = nkv * KV_HEAD_BYTES / 16, t0 = get_group_id(0) * 16;
  for (uint i = get_local_id(0); i < 2 * 16 * W; i += get_local_size(0)) {
    const bool is_v = i >= 16 * W;
    const uint j = is_v ? i - 16 * W : i, t = t0 + j / W, w = j % W;
    uint ri = 0;
    while (ri + 1 < PROMPT_MAX_RUNS && t >= runs[ri].row0 + runs[ri].n) ri++;
    __global const PromptPlan *pp = runs + ri;
    if (t < pp->row0 || t - pp->row0 >= pp->n) continue;
    const uint pos = pp->pos0 + (t - pp->row0);
    const ulong cell = kv_cell(kv_page(pt, npp, pp->slot, pos), pos) * nkv * KV_HEAD_BYTES;
    ((__global uint4 *)((is_v ? hv : hk) + cell))[w] = (is_v ? sv : sk)[(ulong)t * W + w];
  }
}

static inline void prompt_index_key(__global float *iq, __global const float *qn, __global uchar *raw,
                                    __global const uint *pt, uint npp, __global const PromptPlan *runs,
                                    __global const uint *ppos_all, uint pstride, uint c, uint C, float fs, uint yl,
                                    uint yh, __local float x[Q_IDX_D], __local float red[64]) {
  uint g = get_group_id(0), t = get_group_id(1), d = get_local_id(0);
  RUN_OF_ROW(t)
  __global const uint *ppos = ppos_all + (ulong)ri * pstride;
  uint pos = pp->pos0 + t, b = pos / Q_IDX_BLOCK;
  __global float *r = iq + ((ulong)pp->row0 + t) * (Q_IDX_H + 1) * Q_IDX_D;
  if (g < Q_IDX_H) {
    float v = r[g * Q_IDX_D + d];
    float ss = wg_sum(v * v, red);
    x[d] = v * rsqrt(ss / (float)Q_IDX_D + Q_EPS) * qn[d];
    barrier(CLK_LOCAL_MEM_FENCE);
    r[g * Q_IDX_D + d] = rope_at(x, d, ppos, pos_entry(pp, t), fs, yl, yh);
    return;
  }
  if (b % C != c) return;
  x[d] = r[Q_IDX_H * Q_IDX_D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  ulong lp = kv_cell(kv_page(pt, npp, pp->slot, pos) / C, pos);
  if (d < Q_IDX_D / 32) q8_0_store(x + 32 * d, raw + lp * IDX_KEY_BYTES + d * Q8_BLOCK);
}

static inline void prompt_index_pool(__global const uchar *raw, __global const uint *pt, uint npp,
                                     __global const float *kn, __global float *pooled,
                                     __global const PromptPlan *runs, __global const uint *ppos_all, uint pstride,
                                     uint c, uint C, float fs, uint yl, uint yh, __local float blk[Q_IDX_D],
                                     __local float red[64]) {
  RUN_OF_GROUP()
  __global const uint *ppos = ppos_all + (ulong)ri * pstride;
  uint b = pp->pos0 / Q_IDX_BLOCK + get_group_id(0), d = get_local_id(0);
  uint last = Q_IDX_BLOCK * b + Q_IDX_BLOCK - 1;
  if (last < pp->pos0 || last >= pp->pos0 + pp->n || b % C != c) return;
  const uint lpage = kv_page(pt, npp, pp->slot, Q_IDX_BLOCK * b) / C;
  __global const uchar *rk = raw + kv_cell(lpage, 0) * IDX_KEY_BYTES;
  float mean = 0.0f;
  for (uint t = 0; t < Q_IDX_BLOCK; t++) mean += q8_0_load(rk + (ulong)t * IDX_KEY_BYTES, d);
  mean *= 1.0f / Q_IDX_BLOCK;
  float ss = wg_sum(mean * mean, red);
  blk[d] = mean * rsqrt(ss / (float)Q_IDX_D + Q_EPS) * kn[d];
  barrier(CLK_LOCAL_MEM_FENCE);
  pooled[(ulong)lpage * Q_IDX_D + d] = rope_at(blk, d, ppos, Q_IDX_BLOCK * get_group_id(0), fs, yl, yh);
}
