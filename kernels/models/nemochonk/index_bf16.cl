// NoPE token index. Scores include the full key span; only the causal prefix enters top-k.
#include "step.h"
#include "plan.h"
#include "nano_hc.h"
#include "attention_cells.h"
#include "kernel_sizes.h"
#define INDEX_BF16
#include "nano_indexer.h"

// The page allocator preserves parity. Strip the owner bit only for the local index cache.
static inline ulong index_cell(__global const uint *pt, uint npp, uint slot, uint pos, uint cards) {
  return kv_cell(kv_page(pt, npp, slot, pos) / cards, pos);
}

static inline uint index_position(uint i, uint cards, uint card) {
  return (i / KV_PAGE_CELLS * cards + card) * KV_PAGE_CELLS + i % KV_PAGE_CELLS;
}

static inline uint index_owned(uint n, uint card) {
  uint pages = n / KV_PAGE_CELLS;
  return ((pages + 1 - card) / 2) * KV_PAGE_CELLS + (pages % 2 == card ? n % KV_PAGE_CELLS : 0);
}

// LayerNorm precedes the query projection and follows the key projection. Only keys are paged.
REQD_SG __kernel void index_norm(__global const ushort *x, __global const ushort *w, __global const ushort *b,
                                 uint width, __global ushort *out, __global const uint *pt, uint npp,
                                 uint slot, uint pos, uint cards, uint card, __global const StepPlan *step,
                                 __global ushort *host, uint resident, __global const uint *physical) {
  __local float red[64];
  uint r = get_group_id(0), d = get_local_id(0);
  pos = step ? step->rows[r].pos : pos + r;
  if (step) slot = step->rows[r].slot;
  if (npp && pos / KV_PAGE_CELLS % cards != card) return;
  x += r * width;
  float sum = 0.f;
  for (uint i = d; i < width; i += 128) sum += bf16_to_f32(x[i]);
  float mean = wg_sum(sum, red) / width, ss = 0.f;
  for (uint i = d; i < width; i += 128) {
    float t = bf16_to_f32(x[i]) - mean;
    ss += t * t;
  }
  float inv = rsqrt(wg_sum(ss, red) / width + (float)NANO_IDX_EPS);
  ulong row = npp ? index_cell(pt, npp, slot, pos, cards) : r;
  for (uint i = d; i < width; i += 128) {
    ushort y = f32_to_bf16((bf16_to_f32(x[i]) - mean) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
    if (!host || row < resident / cards) out[row * width + i] = y;
    if (host) {
      ulong dst = physical ? index_cell(physical, npp, slot, pos, cards) : kv_cell(pos / KV_PAGE_CELLS / cards, pos);
      host[dst * width + i] = y;
    }
  }
}

__kernel void index_scores(__global const ushort *q, __global const ushort *keys, __global const ushort *weights,
                           __global const uint *pt, uint npp, uint slot, uint length, __global float *scores,
                           uint cards, uint card, __global const StepPlan *step,
                           __global const ushort *host, uint resident) {
  uint i = get_global_id(0), r = get_group_id(1), t = index_position(i, cards, card);
  if (t >= (step ? step->rows[r].pos + 1 : length)) return;
  if (step) slot = step->rows[r].slot;
  ulong cell = index_cell(pt, npp, slot, t, cards);
  if (host && cell >= resident / cards) {
    cell -= resident / cards;
    keys = host;
  }
  scores[(ulong)r * length + i] = index_score(q + r * 512, keys + cell * 128, weights + r * 4);
}

#ifndef ENGINE_HPG
// Prompt XMX indexer: 4 subgroups cover 64 local keys (16/subgroup) x 16 query rows (8 dpas_bf16 per key load).
// Exact BF16xBF16->FP32 dot products; works for any KV_PAGE_CELLS (lane i loads its own paged key row).
REQD_SG __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void index_scores_xmx(__global const ushort *q, __global const ushort *keys, __global const ushort *weights,
                               __global const uint *pt, uint npp, uint slot, uint rows, uint length,
                               __global float *scores, uint cards, uint card,
                               __global const ushort *host, uint resident) {
  const uint i = get_global_id(0);
  const uint r0 = get_group_id(1) * 16;
  const uint t = index_position(i, cards, card);
  const bool valid = t < length;
  ulong cell = valid ? index_cell(pt, npp, slot, t, cards) : 0ul;
  if (host && cell >= resident / cards) {
    cell -= resident / cards;
    keys = host;
  }
  __global const uint *krow = (__global const uint *)(keys + cell * 128);
  const uint rem = rows > r0 ? rows - r0 : 0u;
  float8 acc0 = (float8)0.f, acc1 = (float8)0.f, acc2 = (float8)0.f, acc3 = (float8)0.f;
  float8 acc4 = (float8)0.f, acc5 = (float8)0.f, acc6 = (float8)0.f, acc7 = (float8)0.f;
  __attribute__((opencl_unroll_hint)) for (uint d = 0; d < 128; d += 16) {
    const int8 b = valid ? as_int8(vload8(d >> 4, krow)) : (int8)0;
    acc0 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 0) * 4)), b, acc0);
    if (rem > 2)  acc1 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 2) * 4)), b, acc1);
    if (rem > 4)  acc2 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 4) * 4)), b, acc2);
    if (rem > 6)  acc3 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 6) * 4)), b, acc3);
    if (rem > 8)  acc4 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 8) * 4)), b, acc4);
    if (rem > 10) acc5 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 10) * 4)), b, acc5);
    if (rem > 12) acc6 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 12) * 4)), b, acc6);
    if (rem > 14) acc7 = dpas_bf16(sg_load_16b_8x16(q, 256, rows * 4, 256, (int)d, (int)((r0 + 14) * 4)), b, acc7);
  }
  if (!valid) return;
  const float s = 0.08838834764831845f;
  #define STORE_ROW(m, d4) do {                                                        \
    const uint r = r0 + (m);                                                           \
    if (r < rows) {                                                                    \
      float sc = 0.f;                                                                  \
      if (weights) {                                                                   \
        ushort4 w = vload4(r, weights);                                                \
        sc += (bf16_to_f32(w.s0) * .5f) * fmax((d4).s0 * s, 0.f);                      \
        sc += (bf16_to_f32(w.s1) * .5f) * fmax((d4).s1 * s, 0.f);                      \
        sc += (bf16_to_f32(w.s2) * .5f) * fmax((d4).s2 * s, 0.f);                      \
        sc += (bf16_to_f32(w.s3) * .5f) * fmax((d4).s3 * s, 0.f);                      \
      } else {                                                                         \
        sc = fmax((d4).s0, 0.f) + fmax((d4).s1, 0.f) + fmax((d4).s2, 0.f) + fmax((d4).s3, 0.f); \
      }                                                                                \
      scores[(ulong)r * length + i] = sc;                                              \
    }                                                                                  \
  } while (0)
  STORE_ROW(0, acc0.lo);  STORE_ROW(1, acc0.hi);
  STORE_ROW(2, acc1.lo);  STORE_ROW(3, acc1.hi);
  STORE_ROW(4, acc2.lo);  STORE_ROW(5, acc2.hi);
  STORE_ROW(6, acc3.lo);  STORE_ROW(7, acc3.hi);
  STORE_ROW(8, acc4.lo);  STORE_ROW(9, acc4.hi);
  STORE_ROW(10, acc5.lo); STORE_ROW(11, acc5.hi);
  STORE_ROW(12, acc6.lo); STORE_ROW(13, acc6.hi);
  STORE_ROW(14, acc7.lo); STORE_ROW(15, acc7.hi);
  #undef STORE_ROW
}
#endif

// Each card can contribute at most budget tokens. Counts follow from the causal prefix,
// including the partial final page, so no count travels with the two candidate planes.
REQD_SG __kernel void index_candidates(__global const float *scores, uint length, uint pos, uint budget,
                                       uint card, __global uint *pairs, __global const StepPlan *step) {
  __local uint hist[TOPK_HIST], scan[TOPK_WG];
  uint r = get_group_id(0), n = index_owned((step ? step->rows[r].pos : pos + r) + 1, card);
  __global uint *ids = pairs + (ulong)r * 2 * budget;
  __global float *values = (__global float *)(ids + budget);
  uint got = topk_select(scores + (ulong)r * length, n, budget, ids, values, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint i = get_local_id(0); i < got; i += TOPK_WG) ids[i] = index_position(ids[i], 2, card);
}

REQD_SG __kernel void index_join(__global const uint *a, __global const uint *b, uint card, uint length,
                                 uint pos, uint budget, __global float *scores, __global uint *cells,
                                 __global uint *count, __global const StepPlan *step) {
  __local uint hist[TOPK_HIST], scan[TOPK_WG], ids[2 * NANO_IDX_TOPK];
  uint r = get_group_id(0), n = (step ? step->rows[r].pos : pos + r) + 1;
  cells += (ulong)r * budget;
  if (n <= budget) {
    causal_cells(n, get_local_id(0), get_local_size(0), cells, count + r);
    return;
  }
  uint owned = index_owned(n, card);
  uint na = min(budget, owned), nb = min(budget, n - owned);
  a += (ulong)r * 2 * budget;
  b += (ulong)r * 2 * budget;
  scores += (ulong)r * length;
  index_insert(a, (__global const float *)(a + budget), na, b, nb, ids, scores);
  index_insert(b, (__global const float *)(b + budget), nb, a, na, ids, scores);
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  index_merge(scores, na + nb, budget, ids, cells, 0, hist, scan);
  if (!get_local_id(0)) count[r] = budget;
}

REQD_SG __kernel void index_select(__global const float *scores, uint length, uint pos, uint budget,
                                   __global uint *cells, __global uint *count, __global float *best,
                                   __global const StepPlan *step) {
  __local uint hist[TOPK_HIST], scan[TOPK_WG];
  uint r = get_group_id(0), n = (step ? step->rows[r].pos : pos + r) + 1;
  cells += (ulong)r * budget;
  if (n <= budget) {
    causal_cells(n, get_local_id(0), get_local_size(0), cells, count + r);
    return;
  }
  index_merge(scores + (ulong)r * length, n, budget, 0, cells, best + (ulong)r * budget, hist, scan);
  if (!get_local_id(0)) count[r] = budget;
}
