// Qwen routing. RT_EXPERTS is the tuned row width; RT_USED winners fit in one sub-group at every row width.
#ifndef KERNELS_SHARED_QWEN_FAMILY_ROUTER_H
#define KERNELS_SHARED_QWEN_FAMILY_ROUTER_H

#include "route.h"

// Prompt sums each 32 logits in order; decode sums each lane's terms before the reduction.
static inline float2 rt_softmax(__global const float *logits, bool prompt) {
  const uint lane = sg_lane();
  float v[RT_PER];
  float mx = -INFINITY;
  for (uint j = 0; j < RT_PER; j++) {
    v[j] = logits[lane + RT_SG * j];
    mx = fmax(mx, v[j]);
  }
  mx = sub_group_reduce_max(mx);
  float sum = 0.0f;
  for (uint j = 0; j < RT_PER; j++) {
    const float x = exp(v[j] - mx);
    sum += prompt ? sub_group_reduce_add(x) : x;
  }
  return (float2)(mx, prompt ? sum : sub_group_reduce_add(sum));
}

// Lane k < RT_USED gets (key, id) of winner k and every lane gets the row's softmax maximum and sum.
static inline uint2 rt_select(__global const float *logits, uint experts, bool prompt, __local uint2 *cand, float2 *ms) {
  const uint lane = sg_lane();
  if (experts == RT_EXPERTS) {
    *ms = rt_softmax(logits, prompt);
    uint key[RT_PER];
    for (uint j = 0; j < RT_PER; j++) {
      const float v = logits[lane + RT_SG * j];
      key[j] = topk_key(prompt ? v + 0.0f : v);  // prompt treats -0 as +0
    }
    return rt_top(key, cand);
  }

  // A lane can contribute at most RT_USED winners. Missing entries sort after all real experts.
  const uint2 end = (uint2)(0, experts);
  uint2 q[RT_USED];
  for (uint k = 0; k < RT_USED; k++) q[k] = end;
  float mx = -INFINITY;
  for (uint e = lane; e < experts; e += RT_SG) {
    const float v = logits[e];
    mx = fmax(mx, v);
    uint2 x = (uint2)(topk_key(prompt ? v + 0.0f : v), e);
#pragma unroll
    for (uint k = 0; k < RT_USED; k++) {
      if (x.x > q[k].x || (x.x == q[k].x && x.y < q[k].y)) {
        const uint2 old = q[k];
        q[k] = x;
        x = old;
      }
    }
  }
  mx = sub_group_reduce_max(mx);
  float sum = 0.0f;
  for (uint i = 0; i < experts; i += RT_SG) {
    const uint e = i + lane;
    const float x = e < experts ? exp(logits[e] - mx) : 0.0f;
    sum += prompt ? sub_group_reduce_add(x) : x;
  }
  *ms = (float2)(mx, prompt ? sum : sub_group_reduce_add(sum));

  uint2 win = end;
  for (uint rank = 0; rank < RT_USED; rank++) {
    const uint best = sub_group_reduce_max(q[0].x);
    const uint id = sub_group_reduce_min(q[0].x == best ? q[0].y : experts);
    if (lane == rank) win = (uint2)(best, id);
    if (q[0].y == id) {
#pragma unroll
      for (uint k = 1; k < RT_USED; k++) q[k - 1] = q[k];
      q[RT_USED - 1] = end;
    }
  }
  return win;
}

#endif
