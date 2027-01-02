// Both passes merge in block order. Q_IDX_PARTIAL fills unused tail cells from the next best block.
#ifndef QWEN_FAMILY_SELECTION_H
#define QWEN_FAMILY_SELECTION_H

#include "topk.h"

#define IDX_CAPACITY (Q_IDX_BLOCKS + Q_IDX_PARTIAL)
#define IDX_CAND (2 * IDX_CAPACITY + 2)

// Decode keeps positions sorted. Packed attention needs every whole block on a block boundary.
static inline void selected_cells(uint nkv, bool packed, __global float *merged, uint total, __local const uint *mb,
                                  __global uint *blocks, __global float *scores, __global uint *cells,
                                  __global uint *ncells, __local uint *hist, __local uint *scan) {
  const uint lid = get_local_id(0), tail = nkv % Q_IDX_BLOCK;
  const uint extra = Q_IDX_PARTIAL ? Q_IDX_CELLS - Q_IDX_TOPK - tail : 0;
  const uint want = Q_IDX_BLOCKS + (extra > 0);
  topk_select(merged, total, want, blocks, extra ? scores : 0, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);

  // The last minimum in block order loses a tie for the last whole block.
  uint worst = want;
  if (extra) {
    const float s = lid < want ? scores[lid] : INFINITY;
    const float least = work_group_reduce_min(s);
    worst = work_group_reduce_max(lid < want && s == least ? lid : 0u);
  }
  if (lid < want) {
    const uint first = Q_IDX_BLOCK * mb[blocks[lid]];
    uint at = Q_IDX_BLOCK * lid;
    if (lid == worst && packed) at = Q_IDX_TOPK;
    if (lid > worst) at = at - Q_IDX_BLOCK + (packed ? 0 : extra);
    const uint n = lid == worst ? extra : Q_IDX_BLOCK;
    for (uint k = 0; k < n; k++) cells[at + k] = first + k;
  }
  if (lid < tail) cells[Q_IDX_TOPK + extra + lid] = nkv - tail + lid;
  if (lid == 0) *ncells = Q_IDX_TOPK + extra + tail;
}

#endif
