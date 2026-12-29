// Replay the accepted rows of each slot. A group owns a tile of columns, up to a whole value head.
#pragma once

#include "gdn.h"
#include "step.h"

static inline void gdn_commit_rows(__global const float *u, uint nch, __global const float *gb, __global float *S,
                                   ulong slot_stride, uint nkh, uint nvh, __global const CommitPlan *cp) {
  const uint lv = get_group_id(0), kh = lv % nkh;
  const uint lane = get_group_id(2) * get_local_size(0) + get_local_id(0);
  const uint j = lane / GDN_PARTS, p = lane % GDN_PARTS;
  for (uint run = 0; run < cp->nruns; run++) {
    __global const CommitRun *cr = cp->runs + run;
    __global float *s = S + cr->slot * slot_stride + ((ulong)lv * Q_GDN_D + j) * Q_GDN_D;
    float st[GDN_PER];
    gdn_load(s, p, st);
    for (uint r = cr->row0; r < cr->row0 + cr->n; r++) {
      __global const float *ur = u + (ulong)r * nch;
      // Commit needs no query or output. Each lane can read its key slice without a group barrier.
      float key[GDN_PER];
      gdn_load(ur + (nkh + kh) * Q_GDN_D, p, key);
      float v = ur[(2 * nkh + lv) * Q_GDN_D + j];
      float decay = exp(gb[(ulong)r * 2 * nvh + lv]), beta = gb[(ulong)r * 2 * nvh + nvh + lv];
      gdn_update(st, key, v, decay, beta);
    }
    gdn_store(s, p, st);
  }
}
