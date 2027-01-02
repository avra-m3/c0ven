// Publish routed slots and misses in the packet layout of the including decoder.
#pragma once

#include "qwen-family/router.h"
#include "sync.h"

// Re-normalize the winning probabilities in expert rank order. The return value is the miss count.
static inline uint rt_finish(uint r, int id, float v, int slot, float2 ms, __global int *ids_all, __global float *w_all,
                             __global int *slots_all, __global uint *nmiss, __global MissJob *job) {
  const uint lane = sg_lane();
  float pk = lane < Q_USED ? exp(v - ms.x) / ms.y : 0.0f;
  float tot = 0.0f;
  for (uint k = 0; k < Q_USED; k++) tot += sub_group_broadcast(pk, k);
  float wk = pk / fmax(tot, 6.1035e-5f);
  if (lane < Q_USED) {
    ids_all[r * Q_USED + lane] = id;
    w_all[r * Q_USED + lane] = wk;
    slots_all[r * Q_USED + lane] = slot;
    if (job) job->all[lane] = id;
  }
  // The misses, in rank order: lane k's place is the misses ranked before it.
  uint miss = lane < Q_USED && slot < 0;
  uint at = sub_group_scan_exclusive_add(miss);
  uint n = sub_group_reduce_add(miss);
  if (lane == 0) nmiss[r] = n;
  if (job && miss) {
    job->ids[at] = id;
    job->w[at] = wk;
  }
  return n;
}

// The first lane publishes the count before releasing the step number to the host.
static inline void rt_publish(__global MissJob *job, uint n, __global const StepPlan *plan) {
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  if (sg_lane() == 0) {
    job->nmiss = n;
    svm_release_fence();
    svm_store_release_u32(&job->seq, plan->step);
  }
}

// One sub-group per row. The candidate array has RT_SLM entries.
static inline int route(uint r, __global const float *rl, __global const int *slot_map, __global const float *x,
                        __global int *ids_all, __global float *w_all, __global int *slots_all, __global uint *nmiss,
                        __global MissJob *job, __global const StepPlan *plan, __local uint2 *cand, uint experts) {
  const uint lane = sg_lane();
  __global const float *logits = rl + (ulong)r * (experts + 1);
  float2 ms;
  const uint2 win = rt_select(logits, experts, false, cand, &ms);
  const int id = (int)win.y, slot = lane < Q_USED ? slot_map[id] : 0;
  const uint n = rt_finish(r, id, rt_value(win.x), slot, ms, ids_all, w_all, slots_all, nmiss, job);
  if (!job) return slot;
  if (n > 0)
    for (uint i = lane; i < Q_EMBD / 4; i += SG_SIZE) vstore4(vload4(i, x + (ulong)r * Q_EMBD), i, job->x);
  rt_publish(job, n, plan);
  return slot;
}
