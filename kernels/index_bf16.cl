// NoPE token index. Scores include the full key span; only the causal prefix enters top-k.
#include "step.h"
#include "hc.h"
#include "attention_cells.h"
#define INDEX_BF16
#include "indexer.h"

// LayerNorm precedes the query projection and follows the key projection. Only keys are paged.
REQD_SG __kernel void index_norm(__global const ushort *x, __global const ushort *w, __global const ushort *b,
                                 uint width, __global ushort *out, __global const uint *pt, uint npp,
                                 uint slot, uint pos) {
  __local float red[64];
  uint r = get_group_id(0), d = get_local_id(0);
  x += r * width;
  float sum = 0.f;
  for (uint i = d; i < width; i += 128) sum += bf16_to_f32(x[i]);
  float mean = wg_sum(sum, red) / width, ss = 0.f;
  for (uint i = d; i < width; i += 128) {
    float t = bf16_to_f32(x[i]) - mean;
    ss += t * t;
  }
  float inv = rsqrt(wg_sum(ss, red) / width + 1.e-6f);
  ulong row = npp ? kv_cell(kv_page(pt, npp, slot, pos + r), pos + r) : r;
  for (uint i = d; i < width; i += 128)
    out[row * width + i] = f32_to_bf16((bf16_to_f32(x[i]) - mean) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
}

__kernel void index_scores(__global const ushort *q, __global const ushort *keys, __global const ushort *weights,
                           __global const uint *pt, uint npp, uint slot, uint length, __global float *scores) {
  uint t = get_global_id(0), r = get_group_id(1);
  if (t >= length) return;
  ulong cell = kv_cell(kv_page(pt, npp, slot, t), t);
  scores[(ulong)r * length + t] = index_score(q + r * 512, keys + cell * 128, weights + r * 4);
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
