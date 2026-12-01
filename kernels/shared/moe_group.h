// Deterministic decode-step MoeGroup packing: groups non-negative expert slots into chunks of up to MOE_GROUP_MAX.
// The includer defines MG_USED (experts per token) and optionally MG_WG (defaults to MOE_GROUP_WG(STEP_ROWS)).
#ifndef KERNELS_SHARED_MOE_GROUP_H
#define KERNELS_SHARED_MOE_GROUP_H

#include "builtins.h"
#include "moe_tile.h"
#include "step.h"

#ifndef MG_USED
#error "define MG_USED before including kernels/shared/moe_group.h"
#endif
#ifndef MG_WG
#define MG_WG MOE_GROUP_WG(STEP_ROWS)
#endif
#if STEP_ROWS * MG_USED > MG_WG || STEP_ROWS * SG_SIZE > MG_WG
#error "MG_WG must hold every assignment and one sub-group per row"
#endif

// Packs plan->nrows * MG_USED slot assignments into MoeGroup records, skipping negative slots.
// sl, head_of and scan each hold MG_WG entries in local memory. Called by one work-group of MG_WG items.
static inline void group_slots(__global const int *slots, __global const StepPlan *plan, __global MoeGroup *groups,
                               __global uint *ngroups, __local int *sl, __local uint *head_of, __local uint *scan) {
  const uint a = get_local_id(0), n = plan->nrows * MG_USED;
  sl[a] = a < n ? slots[a] : -1;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int s = sl[a];
  uint rank = 0, lead0 = a;
  if (s >= 0)
    for (uint b = 0; b < a; b++)
      if (sl[b] == s) {
        if (lead0 == a) lead0 = b;
        rank++;
      }
  const uint first = rank - rank % MOE_GROUP_MAX;
  uint leader = first == 0 ? lead0 : a;
  if (s >= 0 && first > 0 && first < rank)
    for (uint b = 0, seen = 0; b < a; b++)
      if (sl[b] == s) {
        if (seen == first) {
          leader = b;
          break;
        }
        seen++;
      }
  const bool head = s >= 0 && leader == a;
  scan[a] = head ? 1u : 0u;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint off = 1; off < MG_WG; off <<= 1) {
    const uint v = a >= off ? scan[a - off] : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    scan[a] += v;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (head) head_of[a] = scan[a] - 1u;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s >= 0) {
    const uint g = head_of[leader];
    groups[g].asg[rank % MOE_GROUP_MAX] = a;
    if (head) {
      uint cnt = 0;
      for (uint b = a; b < n && cnt < MOE_GROUP_MAX; b++) cnt += sl[b] == s;
      groups[g].slot = s;
      groups[g].n = cnt;
    }
  }
  if (a == MG_WG - 1u) *ngroups = scan[MG_WG - 1u];
}

// Single-row fast path for group_slots, run by one sub-group of SG_SIZE: lane a < MG_USED holds assignment a's slot.
static inline void group_row(int slot, __global MoeGroup *groups, __global uint *ngroups) {
  const uint a = sg_lane();
  const int s = a < MG_USED ? slot : -1;
  uint leader = a, rank = 0, cnt = 0;
  for (uint b = 0; b < MG_USED; b++) {
    const int sb = sub_group_broadcast(s, b);
    if (s >= 0 && sb == s) {
      if (b < a) {
        if (leader == a) leader = b;
        rank++;
      } else {
        cnt++;
      }
    }
  }
  const uint head = s >= 0 && leader == a;
  const uint g = (uint)sg_shuffle_ul((ulong)sub_group_scan_exclusive_add(head), leader);
  if (s >= 0) {
    groups[g].asg[rank] = a;
    if (head) {
      groups[g].slot = s;
      groups[g].n = cnt;
    }
  }
  const uint ng = sub_group_reduce_add(head);
  if (a == 0) *ngroups = ng;
}

#endif
