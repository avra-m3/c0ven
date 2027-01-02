// The DFlash 2 drafter's kernels (core/models/shared/qwen-family/dflash.cpp): the main model's features, the norms, the
// block's convolutions, attention over a slot's ring and the MLP's gate. Rows follow a DraftPlan; grids are recorded
// for a width and return past plan->nrows. Each card holds nq query heads and nkv KV heads (docs/DESIGN.md, section 5).
#include "builtins.h"
#include "layout.h"
#include "step.h"
#include "dflash_ops.h"

static inline ushort residual_mean(__global const float *x) {
  float v = x[0];
  for (uint s = 1; s < Q_HC; s++) v += x[s * Q_EMBD];
  return f32_to_bf16(v * Q_HC_MEAN);
}

// Row r's features from the residual's streams after one of the tapped layers (k): their mean, as bf16, into
// out[r][k * Q_EMBD ..]. The decode step's rows. Groups (Q_EMBD / 64, width), 64.
__kernel void df_feat(__global const float *R, uint k, __global const StepPlan *plan, __global ushort *out, uint stride) {
  uint i = get_global_id(0), r = get_group_id(1);
  if (r >= plan->nrows) return;
  __global const float *x = R + (ulong)r * Q_HC_DIM + i;
  out[(ulong)r * stride + k * Q_EMBD + i] = residual_mean(x);
}

// Pack each run's suffix. Split prompt runs mirror their taps on the other drafter rank.
__kernel void p_df_feat(__global const float *R, __global const PromptPlan *runs, uint k, uint r0, uint r1,
                        __global const PromptPlan *packed, __global ushort *out, __global ushort *peer, uint stride) {
  const uint z = get_group_id(2), j = get_group_id(1), i = get_global_id(0);
  if (j >= packed[z].n) return;
  const uint t = runs[z].row0 + runs[z].n - packed[z].n + j;
  if (t < r0 || t >= r1) return;
  __global const float *x = R + (ulong)t * Q_HC_DIM + i;
  const ulong at = ((ulong)packed[z].row0 + j) * stride + k * Q_EMBD + i;
  const ushort value = residual_mean(x);
  out[at] = value;
  if (peer) peer[at] = value;
}

#include "dflash_passes.cl"
