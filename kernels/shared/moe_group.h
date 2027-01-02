// Deterministic decode-step MoeGroup packing: groups non-negative expert slots into chunks of up to MOE_GROUP_MAX.
// The includer defines MG_USED (experts per token) and optionally MG_WG (defaults to MOE_GROUP_WG(STEP_ROWS)).
#ifndef KERNELS_SHARED_MOE_GROUP_H
#define KERNELS_SHARED_MOE_GROUP_H

#include "builtins.h"
#include "group_slots.h"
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
#if MG_WG % SG_SIZE != 0
#error "MG_WG must be a multiple of SG_SIZE"
#endif

#define MG_SCAN_SLM (MG_WG / SG_SIZE)

// Packs plan->nrows * MG_USED slot assignments into MoeGroup records, skipping negative slots.
// sl holds MG_WG entries and scan holds MG_SCAN_SLM entries in local memory. Called by one REQD_SG group of MG_WG.
static inline void group_slots(__global const int *slots, __global const StepPlan *plan, __global MoeGroup *groups,
                               __global uint *ngroups, __local int *sl, __local uint *scan) {
  pack_slots(slots, plan->nrows * MG_USED, MOE_GROUP_MAX, groups, ngroups, sl, scan);
}

// Single-row fast path for group_slots, run by one sub-group of SG_SIZE: lane a < MG_USED holds assignment a's slot.
// A single row routes to distinct experts, so each non-negative slot forms a 1-assignment group.
static inline void group_row(int slot, __global MoeGroup *groups, __global uint *ngroups) {
  const uint a = sg_lane();
  const int s = a < MG_USED ? slot : -1;
  const uint head = s >= 0 ? 1u : 0u;
  const uint g = sub_group_scan_exclusive_add(head);
  if (head) {
    groups[g].asg[0] = a;
    groups[g].slot = s;
    groups[g].n = 1u;
  }
  const uint ng = sub_group_reduce_add(head);
  if (a == 0) *ngroups = ng;
}

#endif
