// NoPE MQA stores projected K and V without Q/K normalization or rotation.
#include "builtins.h"
#include "math.h"
#include "fp8_cache.h"
#include "step.h"
#include "plan.h"
#include "attention_cells.h"
#include "kernel_sizes.h"
#define ATT_BF16
#define ATT_HEADS 16
#define ATT_SLOTS 16
#define ATT_KV 1
#define ATT_D NANO_KV_DIM
#define ATT_FP8_CELL NANO_FP8_BYTES(ATT_D)
#define ATT_CELLS NANO_IDX_TOPK
#define ATT_TWO_PASS
#include "attention_prompt.inc"
#undef ATT_TWO_PASS
#define ATT_FP32_PV
#include "attention_prompt.inc"
#undef ATT_FP32_PV
#include "attention_decode.inc"
// A two-card decode supplies eight query heads per card.
#undef ATT_HEADS
#define ATT_HEADS 8
#define attn_split attn_split8
#define attn_merge attn_merge8
#include "attention_decode.inc"

__kernel void attn_causal(uint pos, __global uint *cells, __global uint *count, __global const StepPlan *step) {
  uint r = get_group_id(0);
  causal_cells((step ? step->rows[r].pos : pos + r) + 1, get_local_id(0), get_local_size(0),
               cells + (ulong)r * ATT_CELLS, count + r);
}

__kernel void attn_store(__global const ushort *k, __global const ushort *v,
                         __global ushort *kc, __global ushort *vc, __global const uint *pt,
                         uint npp, __global const PromptPlan *prompt, __global const StepPlan *step) {
  uint r = get_group_id(0), d = get_local_id(0);
  uint slot = prompt ? prompt->slot : step->rows[r].slot;
  uint pos = prompt ? prompt->pos0 + r : step->rows[r].pos;
  ulong to = kv_cell(kv_page(pt, npp, slot, pos), pos) * ATT_D + d;
  kc[to] = k[r * ATT_D + d];
  vc[to] = v[r * ATT_D + d];
}

REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void attn_store_fp8(__global const ushort *k, __global const ushort *v,
                             __global uchar *kc, __global uchar *vc, __global const uint *pt,
                             uint npp, __global const PromptPlan *prompt, __global const StepPlan *step) {
  const uint r = get_group_id(0), d = get_local_id(0);
  const uint slot = prompt ? prompt->slot : step->rows[r].slot;
  const uint pos = prompt ? prompt->pos0 + r : step->rows[r].pos;
  const ulong cell = kv_cell(kv_page(pt, npp, slot, pos), pos);

  __local float ka[ATT_D / SG_SIZE], va[ATT_D / SG_SIZE];
  store_fp8_cell(kc + cell * ATT_FP8_CELL, ATT_D, bf16_to_f32(k[(ulong)r * ATT_D + d]), ka);
  store_fp8_cell(vc + cell * ATT_FP8_CELL, ATT_D, bf16_to_f32(v[(ulong)r * ATT_D + d]), va);
}

// The prompt keeps FP32 query scores. Decode rounds them to BF16 before softmax.
static inline float fp8_scores(__global const ushort *query, __global const uchar *kc,
                               __global const uint *pt, uint npp, uint slot, uint nkv,
                               __global const uint *positions, uint n, bool decode,
                               __local uint *cells, __local float *scores, __local float *red) {
  const uint d = get_local_id(0), sg = sg_id(), lane = sg_lane();
  const uint stripes = ATT_D / SG_SIZE;
  for (uint i = d; i < n; i += ATT_D) {
    const uint pos = positions[i];
    cells[i] = (uint)kv_cell(kv_page(pt, npp, slot, pos), pos);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float q[16];
  for (uint j = 0; j < 16u; ++j) q[j] = bf16_to_f32(query[lane * 16u + j]);
  float mx = -INFINITY;
  const uint blk = (lane * 16u) >> 5;
  for (uint i = sg; i < n; i += stripes) {
    __global const uchar *kcell = kc + (ulong)cells[i] * nkv * ATT_FP8_CELL;
    const uchar sc = kcell[ATT_D + blk];
    const float16 key = e4m3fn_expand(vload16(lane, kcell), sc);
    float dot = 0.f;
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 16u; ++j) dot += q[j] * key[j];
    dot = sg_sum(dot);
    const float score = (decode ? bf16_to_f32(f32_to_bf16(dot)) : dot) * (1.f / 16.f);
    mx = fmax(mx, score);
    if (!lane) scores[i] = score;
  }
  mx = wg_max(mx, red);
  float sum = 0.f;
  for (uint i = d; i < n; i += ATT_D) {
    scores[i] = exp(scores[i] - mx);
    sum += scores[i];
  }
  return wg_sum(sum, red);
}

static inline void attn_split_fp8_impl(uint att_heads, __global const ushort *Q,
                                       __global const uchar *kc, __global const uchar *vc,
                                       __global const uint *pt, uint npp, uint nq, uint nkv,
                                       __global const uint *cells_all, __global const uint *ncells,
                                       __global const StepPlan *plan, __global float *part,
                                       __local uint *cells, __local float *scores, __local float *red) {
  const uint r = get_group_id(1), h = get_group_id(2);
  if (r >= plan->nrows || h >= att_heads) return;
  const uint n = ncells[r], sg = sg_id(), lane = sg_lane(), stripes = ATT_D / SG_SIZE;
  const ulong head = (ulong)r * nq + h;
  const float sum = fp8_scores(Q + head * ATT_D, kc, pt, npp, plan->rows[r].slot, nkv,
                               cells_all + (ulong)r * ATT_CELLS, n, true, cells, scores, red);
  if (sg >= n) return;
  float16 acc = 0;
  for (uint i = sg; i < n; i += stripes) {
    const float p = bf16_to_f32(f32_to_bf16(scores[i] / sum));
    __global const uchar *vcell = vc + (ulong)cells[i] * nkv * ATT_FP8_CELL;
    const float16 values = e4m3fn_expand(vload16(lane, vcell), vcell[ATT_D + lane / 2]);
    acc = fma((float16)p, values, acc);
  }
  vstore16(acc, lane, part + (head * stripes + sg) * ATT_D);
}

REQD_SG __kernel void attn_split_fp8(__global const ushort *Q, __global const uchar *kc, __global const uchar *vc,
                                     __global const uint *pt, uint npp, uint nq, uint nkv,
                                     __global const uint *cells_all, __global const uint *ncells,
                                     __global const StepPlan *plan, __global float *part) {
  __local uint cells[ATT_CELLS];
  __local float scores[ATT_CELLS], red[64];
  attn_split_fp8_impl(16u, Q, kc, vc, pt, npp, nq, nkv, cells_all, ncells, plan, part, cells, scores, red);
}

REQD_SG __kernel void attn_split8_fp8(__global const ushort *Q, __global const uchar *kc, __global const uchar *vc,
                                      __global const uint *pt, uint npp, uint nq, uint nkv,
                                      __global const uint *cells_all, __global const uint *ncells,
                                      __global const StepPlan *plan, __global float *part) {
  __local uint cells[ATT_CELLS];
  __local float scores[ATT_CELLS], red[64];
  attn_split_fp8_impl(8u, Q, kc, vc, pt, npp, nq, nkv, cells_all, ncells, plan, part, cells, scores, red);
}

// Each lane decodes one cell. A group of eight heads shares both its key and value.
static inline ushort16 fp8_fragment(__global const uchar *cell, uint d) {
  const uchar16 codes = vload16(0, cell + d);
  const uchar scale = cell[ATT_D + d / 32];
  return e4m3fn_expand_bf16(codes, scale);
}

static inline float8 fp8_reduce_heads(float8 x, bool maximum, __local float8 *red) {
  for (uint i = 1; i < 16; i *= 2) {
    const float8 other = sg_xor_f8(x, i);
    x = maximum ? fmax(x, other) : x + other;
  }
  if (!sg_lane()) red[sg_id()] = x;
  barrier(CLK_LOCAL_MEM_FENCE);
  x = red[sg_lane()];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = 1; i < 16; i *= 2) {
    const float8 other = sg_xor_f8(x, i);
    x = maximum ? fmax(x, other) : x + other;
  }
  return x;
}

REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void p_attn_fp8(__global const ushort *Q, __global const uint *pt, __global const uchar *kc,
                         __global const uchar *vc, uint nq, uint nkv, __global const uint *cells_all,
                         __global const uint *ncells, __global const PromptPlan *pp, __global ushort *o16,
                         __global float *o32, uint npp) {
  const uint h = get_group_id(0) * (o32 ? 1u : 8u), t = get_group_id(1);
  if (t >= pp->n || h >= nq) return;
  const uint d = get_local_id(0);
  const ulong r = pp->row0 + t, head = r * nq + h;
  const uint n = ncells[r];
  if (!n) return;

  __local uint cells[ATT_CELLS];
  __local ushort q[8 * ATT_D];
  __local union {
    float scores[ATT_CELLS + 64];
    ushort probabilities[8 * ATT_CELLS];
  } scratch;
  __local float8 red[16];
  if (o32) {
    __local float *scores = scratch.scores;
    const float sum = fp8_scores(Q + head * ATT_D, kc, pt, npp, pp->slot, nkv,
                                cells_all + r * ATT_CELLS, n, false, cells, scores, scores + ATT_CELLS);
    float acc = 0.f;
    for (uint i = 0; i < n; ++i) {
      __global const uchar *vcell = vc + (ulong)cells[i] * nkv * ATT_FP8_CELL;
      acc = fma(scores[i] / sum, e4m3fn_to_f32(vcell[d], vcell[ATT_D + d / 32]), acc);
    }
    o32[head * ATT_D + d] = acc;
    return;
  }

  const uint lane = sg_lane(), sg = sg_id();
  for (uint j = 0; j < 8; ++j) q[sg * 128 + j * 16 + lane] = Q[(head + j) * ATT_D + d];
  for (uint i = d; i < n; i += ATT_D) {
    const uint pos = cells_all[r * ATT_CELLS + i];
    cells[i] = (uint)kv_cell(kv_page(pt, npp, pp->slot, pos), pos);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // One lane holds the scores of up to eight keys for each of the eight heads.
  float8 scores[ATT_CELLS / ATT_D], peak = (float8)(-INFINITY);
  __attribute__((opencl_unroll_hint)) for (uint b = 0; b < ATT_CELLS / ATT_D; ++b) {
    const uint i = b * ATT_D + d;
    float8 s0 = 0, s1 = 0;
    if (i - lane < n) {
      __global const uchar *key = kc + (ulong)cells[i < n ? i : 0] * nkv * ATT_FP8_CELL;
      for (uint j = 0; j < ATT_D; j += 32) {
        s0 = dpas_bf16(as_short8(sg_read_local_us8(q + j * 8)), as_int8(fp8_fragment(key, j)), s0);
        s1 = dpas_bf16(as_short8(sg_read_local_us8(q + j * 8 + 128)), as_int8(fp8_fragment(key, j + 16)), s1);
      }
    }
    scores[b] = i < n ? (s0 + s1) * (1.f / 16.f) : (float8)(-INFINITY);
    peak = fmax(peak, scores[b]);
  }
  peak = fp8_reduce_heads(peak, true, red);
  float8 sum = 0;
  __attribute__((opencl_unroll_hint)) for (uint b = 0; b < ATT_CELLS / ATT_D; ++b) {
    scores[b] = exp(scores[b] - peak);
    sum += scores[b];
  }
  sum = fp8_reduce_heads(sum, false, red);
  __local ushort *p = scratch.probabilities;
  __attribute__((opencl_unroll_hint)) for (uint b = 0; b < ATT_CELLS / ATT_D; ++b) {
    const uint i0 = b * ATT_D + 16 * sg;
    if (i0 < n) sg_write_local_us8(p + i0 * 8, as_ushort8(nano_pack_bf16(scores[b] / sum)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Compute V^T P^T. Each lane loads one contiguous 16-channel slice from a paged value,
  // while its DPAS column holds the 16 probabilities of a single head.
  float8 lo = 0, hi = 0;
  for (uint i = 0; i < n; i += 16) {
    const uint cell = cells[i + lane < n ? i + lane : 0];
    const ushort16 v = fp8_fragment(vc + (ulong)cell * nkv * ATT_FP8_CELL, 16 * sg);
    const int8 prob = as_int8(vload16(0, p + i * 8 + 16 * (lane % 8)));
    lo = dpas_bf16(as_short8(v.lo), prob, lo);
    hi = dpas_bf16(as_short8(v.hi), prob, hi);
  }
  if (lane < 8) {
    __global ushort *out = o16 + (head + lane) * ATT_D + 16 * sg;
    vstore8(as_ushort8(nano_pack_bf16(lo)), 0, out);
    vstore8(as_ushort8(nano_pack_bf16(hi)), 1, out);
  }
}

__kernel void attn_transpose(__global const ushort *q, __global ushort *qt) {
  uint h = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint heads = get_num_groups(0);
  qt[(r * ATT_D + d) * heads + h] = q[(r * heads + h) * ATT_D + d];
}
