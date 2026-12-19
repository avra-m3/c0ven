// Gated DeltaNet prompt recurrence for Qwen4-35B-A3B.
#include "builtins.h"
#include "layout.h"
#include "step.h"
#define GDN_K Q_GDN_D
#include "gdn_prompt.h"

REQD_SG __kernel void p_gdn_recur(__global const float *u, uint nch, __global const float *gb,
                                  __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                  __global const PromptPlan *runs, __global float *raw) {
  __local float part[2][2][GR][16];
  gdn_prompt_recur(u, nch, gb, S, slot_stride, nkh, nvh, runs, raw, part);
}
