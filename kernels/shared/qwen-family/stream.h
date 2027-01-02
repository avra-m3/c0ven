// Claim and gather resident KV pages for a decode step.
#pragma once

#include "plan.h"
#include "sync.h"

// where maps a page to a ring slot; spage maps back. mark and ref hold the last claim and read epochs.
// CLOCK keeps this epoch's pages and gives the preceding epoch a second chance. kst holds the hand,
// epoch, miss count, reserved word and ring size. The core claims ahead pages too (ADR-0008).
static inline void kvs_claim_core(__global const uint *pt, uint npp, uint npages, __global const uint *cells_all,
                                  __global uint *ncells, __global const StepPlan *plan, __global uint *where,
                                  __global uint *spage, __global uint *ref, __global uint *mark, __global uint *kst,
                                  uint ahead, __global uint *miss, uint maxmiss, __local uint *nm,
                                  __global uint *req, __global uint *failed) {
  const uint lid = get_local_id(0), W = get_local_size(0), R = kst[4];
  uint epoch = kst[1] + 1;
  // Zero denotes unclaimed. Clear old stamps before the counter wraps into it.
  if (!epoch) {
    for (uint p = lid; p < npages; p += W) mark[p] = 0;
    for (uint s = lid; s < R; s += W) ref[s] = 0;
    barrier(CLK_GLOBAL_MEM_FENCE);
    epoch = 2;
  }
  // The high bit reports an invalid required mapping; lookahead may extend past mapped pages.
  if (lid == 0) *nm = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint r = 0; r < plan->nrows; r++) {
    const uint n = ncells[r], slot = plan->rows[r].slot, pos0 = plan->rows[r].pos;
    __global const uint *cells = cells_all + (ulong)r * Q_IDX_CELLS;
    for (uint i = lid; i < n + ahead; i += W) {
      uint p;
      if (i < n) {
        const uint pos = cells[i];
        if (pos % KV_PAGE_CELLS != 0 && i > 0 && cells[i - 1] == pos - 1) continue;  // the page's first cell claims it
        p = kv_page(pt, npp, slot, pos);
      } else {  // the logical pages after the row's
        const uint lp = pos0 / KV_PAGE_CELLS + 1 + (i - n);
        if (lp >= npp) continue;
        p = pt ? pt[slot * npp + lp] : slot * npp + lp;
      }
      if (p >= npages) {
        if (i < n) atomic_or(nm, 0x80000000u);
        continue;
      }
      if (atomic_xchg(&mark[p], epoch) == epoch) continue;  // claimed already this step
      const uint s = where[p];
      if (s != KV_NO_PAGE) {
        if (s < R) ref[s] = epoch;
        else atomic_or(nm, 0x80000000u);
        continue;
      }
      const uint k = atomic_inc(nm);
      if (k < maxmiss) miss[2 * k] = p;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (lid != 0) return;
  uint n = *nm <= maxmiss ? *nm : 0;
  uint hand = kst[0] < R ? kst[0] : 0;
  for (uint k = 0; k < n; k++) {
    const uint p = miss[2 * k];
    // One lap clears the preceding epoch. A second without a victim means all slots are live.
    ulong left = 2ul * R;
    while (left) {
      const uint e = ref[hand];
      if (e != epoch && e + 1 != epoch) break;
      if (e + 1 == epoch) ref[hand] = 0;
      hand = hand + 1 < R ? hand + 1 : 0;
      --left;
    }
    if (!left) {
      n = k;
      break;
    }
    const uint old = spage[hand];
    if (old != KV_NO_PAGE && where[old] == hand) where[old] = KV_NO_PAGE;
    spage[hand] = p;
    where[p] = hand;
    ref[hand] = epoch;
    miss[2 * k + 1] = hand;
    if (req) req[2 + k] = p;
    hand = hand + 1 < R ? hand + 1 : 0;
  }
  if (n != *nm) {
    // No attention split may follow an unresolved mapping. Still release staged host waits.
    for (uint r = 0; r < plan->nrows; ++r) ncells[r] = 0;
    *failed = 1;
  }
  kst[0] = hand;
  kst[1] = epoch;
  kst[2] = n;
  if (req) {
    req[1] = n;
    svm_release_fence();
    svm_store_release_u32(req, plan->step);
  }
}

// Misses are (page, slot) pairs. A staged transfer and a direct one use the same ordering.
static inline void kvs_gather_core(__global const uchar *kh, __global const uchar *vh, __global uchar *kc,
                                   __global uchar *vc, uint nkv, __global const uint *kst,
                                   __global const uint *miss, uint maxmiss, bool staged) {
  const uint lid = get_local_id(0), W = get_local_size(0), n = min(kst[2], maxmiss);
  const ulong words = (ulong)KV_PAGE_CELLS * nkv * KV_HEAD_BYTES / 16;
  for (uint k = get_group_id(0); k < n; k += get_num_groups(0)) {
    const ulong src = staged ? k : miss[2 * k], s = miss[2 * k + 1];
    __global const uint4 *sk = (__global const uint4 *)kh + src * words;
    __global const uint4 *sv = (__global const uint4 *)vh + src * words;
    __global uint4 *dk = (__global uint4 *)kc + s * words, *dv = (__global uint4 *)vc + s * words;
    for (ulong i = lid; i < words; i += W) {
      dk[i] = sk[i];
      dv[i] = sv[i];
    }
  }
}
