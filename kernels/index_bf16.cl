// NoPE token index. Scores include the full key span; only the causal prefix enters top-k.
#include "step.h"
#include "plan.h"
#include "nano_hc.h"
#include "nano_attention_cells.h"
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
                                 uint slot, uint pos, uint cards, uint card, __global const StepPlan *step) {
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
  float inv = rsqrt(wg_sum(ss, red) / width + 1.e-6f);
  ulong row = npp ? index_cell(pt, npp, slot, pos, cards) : r;
  for (uint i = d; i < width; i += 128)
    out[row * width + i] = f32_to_bf16((bf16_to_f32(x[i]) - mean) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
}

__kernel void index_scores(__global const ushort *q, __global const ushort *keys, __global const ushort *weights,
                           __global const uint *pt, uint npp, uint slot, uint length, __global float *scores,
                           uint cards, uint card, __global const StepPlan *step) {
  uint i = get_global_id(0), r = get_group_id(1), t = index_position(i, cards, card);
  if (t >= (step ? step->rows[r].pos + 1 : length)) return;
  if (step) slot = step->rows[r].slot;
  ulong cell = index_cell(pt, npp, slot, t, cards);
  scores[(ulong)r * length + i] = index_score(q + r * 512, keys + cell * 128, weights + r * 4);
}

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
  __local uint hist[TOPK_HIST], scan[TOPK_WG], ids[2 * 2048];
  uint r = get_group_id(0), n = (step ? step->rows[r].pos : pos + r) + 1;
  cells += (ulong)r * budget;
  if (n <= budget) {
    causal_cells(n, cells, count + r);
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
                                   __global uint *cells, __global uint *count, __global float *best) {
  __local uint hist[TOPK_HIST], scan[TOPK_WG];
  uint r = get_group_id(0), n = pos + r + 1;
  cells += (ulong)r * budget;
  if (n <= budget) {
    causal_cells(n, cells, count + r);
    return;
  }
  index_merge(scores + (ulong)r * length, n, budget, 0, cells, best + (ulong)r * budget, hist, scan);
  if (!get_local_id(0)) count[r] = budget;
}
