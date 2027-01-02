// One group per expert and chunk of limit assignments, in first-assignment order.
// A REQD_SG work-group holds every assignment; scan needs one word per sub-group.
#pragma once

#include "builtins.h"
#include "moe_tile.h"

static inline void pack_slots(__global const int *slots, uint n, uint limit, __global MoeGroup *groups,
                              __global uint *ngroups, __local int *sl, __local uint *scan) {
  const uint a = get_local_id(0);
  const uint sg = sg_id(), lane = sg_lane(), nsg = get_num_sub_groups();
  sl[a] = a < n ? slots[a] : -1;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int s = sl[a];
  uint prev = 0;
  if (s >= 0)
    for (uint b = 0; b < a; b++) prev += (uint)(sl[b] == s);
  const uint head = (s >= 0 && (prev % limit) == 0u) ? 1u : 0u;
  const uint sg_off = sub_group_scan_exclusive_add(head);
  const uint sg_tot = sub_group_reduce_add(head);
  if (lane == 0) scan[sg] = sg_tot;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint grp_off = 0, total = 0;
  for (uint i = 0; i < nsg; i++) {
    if (i < sg) grp_off += scan[i];
    total += scan[i];
  }
  if (head) {
    const uint g = grp_off + sg_off;
    uint cnt = 0;
    for (uint b = a; b < n && cnt < limit; b++)
      if (sl[b] == s) groups[g].asg[cnt++] = b;
    groups[g].slot = s;
    groups[g].n = cnt;
  }
  if (a == 0) *ngroups = total;
}
