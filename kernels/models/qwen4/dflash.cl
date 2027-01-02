// DFlash 2 block drafting for Qwen4-35B-A3B.
#include "builtins.h"
#include "layout.h"
#include "step.h"

#include "dflash_ops.h"

// Copy eight BF16 channels per lane as one aligned sub-group block. A feature is the mixed attention
// input of the layer following target k, already in BF16 for the projections.
#if Q_EMBD % DF_FEAT_TILE || DF_FEAT_TILE != 64 * 8
#error "feature copies take whole work-groups of 64 lanes, eight channels each"
#endif
static inline void df_copy_feat(__global const ushort *x, __global ushort *out) {
  const uint i = get_group_id(0) * DF_FEAT_TILE + sg_id() * SG_SIZE * 8;
  sg_write_us8(out + i, sg_read_us8(x + i));
}

REQD_SG __kernel void df_feat(__global const ushort *x, uint k, __global const StepPlan *plan, __global ushort *out, uint stride) {
  const uint r = get_group_id(1);
  if (r < plan->nrows)
    df_copy_feat(x + (ulong)r * Q_EMBD, out + (ulong)r * stride + k * Q_EMBD);
}

// Concatenate the reachable suffixes in run order, skipping empty ones.
REQD_SG __kernel void p_df_feat(__global const ushort *x, __global const PromptPlan *runs, uint k,
                                __global const PromptPlan *packed,
                                __global ushort *out, uint stride) {
  const uint z = get_group_id(2), j = get_group_id(1);
  const uint n = runs[z].n, m = packed[z].n;
  if (j >= m) return;
  const uint t = runs[z].row0 + n - m + j;
  df_copy_feat(x + (ulong)t * Q_EMBD, out + ((ulong)packed[z].row0 + j) * stride + k * Q_EMBD);
}

#include "dflash_passes.cl"
