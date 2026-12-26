// The Gated DeltaNet recurrence over a prompt chunk (docs/spec/MODEL_LAYER.md, 2.5), token after token. A value
// head's GDN_K x GDN_K state S (S[i][c]: column c, row i) is split by row: sub-group r holds rows GDN_PROMPT_ROWS r ..
// GDN_PROMPT_ROWS r + GDN_PROMPT_ROWS - 1 of GDN_PROMPT_COLS columns, a column a lane, in registers; the sub-groups
// add their partial dot products in local memory. The loop that updates S and takes S q also takes the next token's
// S k: one barrier a token, each sum in order (docs/measurements/MEASUREMENTS.md#2026-10-15-prompt-gdn-fused-loop).
#ifndef KERNELS_SHARED_GDN_PROMPT_H
#define KERNELS_SHARED_GDN_PROMPT_H

#include "builtins.h"
#include "step.h"

#ifndef GDN_K
#error "define GDN_K before including kernels/shared/gdn_prompt.h"
#endif
#ifndef GDN_PROMPT_GR
#error "define GDN_PROMPT_GR before including kernels/shared/gdn_prompt.h"
#endif
#ifndef GDN_PROMPT_COLS
#error "define GDN_PROMPT_COLS before including kernels/shared/gdn_prompt.h"
#endif
#if GDN_PROMPT_GR != 4
#error "the prompt recurrence sums four sub-group parts"
#endif

#define GDN_PROMPT_TILES (GDN_K / GDN_PROMPT_COLS)  // work-groups per local value head
#define GDN_PROMPT_ROWS (GDN_K / GDN_PROMPT_GR)     // state rows per sub-group

// Groups (nvh GDN_PROMPT_TILES): work-group g takes columns GDN_PROMPT_COLS (g % GDN_PROMPT_TILES) .. + GDN_PROMPT_COLS
// - 1 of local value head g / GDN_PROMPT_TILES; GDN_PROMPT_GR x GDN_PROMPT_COLS work-items.
// u rows hold [q | k | v] (nch values), gb rows g[nvh] then beta[nvh]. raw[t][lv][c] receives the head's output
// before its norm, scaled by 1/sqrt(GDN_K).
__attribute__((always_inline)) static inline void gdn_prompt_recur(
    __global const float *u, uint nch, __global const float *gb, __global float *S, ulong slot_stride, uint nkh,
    uint nvh, __global const PromptPlan *runs, __global float *raw,
    __local float (*part)[2][GDN_PROMPT_GR][GDN_PROMPT_COLS]) {
  __global const PromptPlan *pp = runs + get_group_id(2);  // one launch for all the chunk's runs
  // part: [token % 2][S k or S q][sub-group][lane]
  const uint lv = get_group_id(0) / GDN_PROMPT_TILES, cb = get_group_id(0) % GDN_PROMPT_TILES, lane = sg_lane(),
             r = sg_id();
  const uint c = GDN_PROMPT_COLS * cb + lane, kh = lv % nkh, i0 = GDN_PROMPT_ROWS * r;
  __global float *s_col = S + pp->slot * slot_stride + ((ulong)lv * GDN_K + c) * GDN_K + i0;
  const uint n = pp->n;
  if (n == 0) return;
  u += (ulong)pp->row0 * nch;
  gb += (ulong)pp->row0 * 2 * nvh;
  raw += (ulong)pp->row0 * nvh * GDN_K;
  float s[GDN_PROMPT_ROWS];
  for (uint i = 0; i < GDN_PROMPT_ROWS; i++) s[i] = s_col[i];
  const float scale = rsqrt((float)GDN_K);
  // Each token's inputs are loaded two tokens ahead.
  float qv[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], kv[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], v, ga, be;
#define GDN_LOAD(tt)                                                                 \
  {                                                                                  \
    __global const float *row_ = u + (ulong)(tt) * nch;                              \
    for (uint b = 0; b < GDN_PROMPT_ROWS / GDN_PROMPT_COLS; b++) {                   \
      qv[b] = row_[kh * GDN_K + i0 + GDN_PROMPT_COLS * b + lane];                    \
      kv[b] = row_[(nkh + kh) * GDN_K + i0 + GDN_PROMPT_COLS * b + lane];            \
    }                                                                                \
    v = row_[(2 * nkh + lv) * GDN_K + c];                                            \
    ga = gb[(ulong)(tt) * 2 * nvh + lv];                                             \
    be = gb[(ulong)(tt) * 2 * nvh + nvh + lv];                                       \
  }
  GDN_LOAD(0)
  float qn[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], kn[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], vn = v, dn = exp(ga), bn = be;
  for (uint b = 0; b < GDN_PROMPT_ROWS / GDN_PROMPT_COLS; b++) qn[b] = qv[b], kn[b] = kv[b];
  GDN_LOAD(min(1u, n - 1))
  float sk = 0.0f;
  __attribute__((opencl_unroll_hint)) for (uint i = 0; i < GDN_PROMPT_ROWS; i++)
    sk += s[i] * dn * sub_group_broadcast(kn[i / GDN_PROMPT_COLS], i % GDN_PROMPT_COLS);
  part[0][0][r][lane] = sk;
  for (uint t = 0; t < n; t++) {
    float qc[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], kc[GDN_PROMPT_ROWS / GDN_PROMPT_COLS], vc = vn, decay = dn,
          beta = bn;
    for (uint b = 0; b < GDN_PROMPT_ROWS / GDN_PROMPT_COLS; b++) qc[b] = qn[b], kc[b] = kn[b];
    for (uint b = 0; b < GDN_PROMPT_ROWS / GDN_PROMPT_COLS; b++) qn[b] = qv[b], kn[b] = kv[b];
    vn = v, dn = exp(ga), bn = be;
    GDN_LOAD(min(t + 2, n - 1))
    barrier(CLK_LOCAL_MEM_FENCE);
    // cur: this token's S k, then its S q. alt: the last token's S q, then the next token's S k.
    __local float (*cur)[GDN_PROMPT_GR][GDN_PROMPT_COLS] = part[t % 2],
                (*alt)[GDN_PROMPT_GR][GDN_PROMPT_COLS] = part[(t + 1) % 2];
    if (r == 0 && t > 0)
      raw[((ulong)(t - 1) * nvh + lv) * GDN_K + c] =
          ((alt[1][0][lane] + alt[1][1][lane]) + (alt[1][2][lane] + alt[1][3][lane])) * scale;
    float dj = beta * (vc - ((cur[0][0][lane] + cur[0][1][lane]) + (cur[0][2][lane] + cur[0][3][lane])));
    // S q for this token and S k for the next, two chains of adds in one loop.
    float out = 0.0f, skn = 0.0f;
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < GDN_PROMPT_ROWS; i++) {
      float si = s[i] * decay + sub_group_broadcast(kc[i / GDN_PROMPT_COLS], i % GDN_PROMPT_COLS) * dj;
      s[i] = si;
      out += si * sub_group_broadcast(qc[i / GDN_PROMPT_COLS], i % GDN_PROMPT_COLS);
      skn += si * dn * sub_group_broadcast(kn[i / GDN_PROMPT_COLS], i % GDN_PROMPT_COLS);
    }
    cur[1][r][lane] = out;
    alt[0][r][lane] = skn;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __local float (*last)[GDN_PROMPT_GR][GDN_PROMPT_COLS] = part[(n - 1) % 2];
  if (r == 0)
    raw[((ulong)(n - 1) * nvh + lv) * GDN_K + c] =
        ((last[1][0][lane] + last[1][1][lane]) + (last[1][2][lane] + last[1][3][lane])) * scale;
  for (uint i = 0; i < GDN_PROMPT_ROWS; i++) s_col[i] = s[i];
#undef GDN_LOAD
}

#endif
