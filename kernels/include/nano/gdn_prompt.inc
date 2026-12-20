// Kernel source included by a Nano module (kernels/attention_bf16.cl, gdn_bf16.cl); not a header: it defines kernels.
// The Gated DeltaNet recurrence over a prompt chunk (docs/spec/MODEL_LAYER.md, 2.5), token after token. A value
// head's K x V state S (S[i][c]: column c, row i) is split four ways by row: sub-group r holds rows 32 r .. 32 r
// + 31 of 16 columns, a column a lane, in registers; the four add their partial dot products in local memory. Four
// times the sub-groups give each EU several chains to overlap. The loop that updates S and takes S q also takes the
// next update's S k: one barrier per update (docs/measurements/MEASUREMENTS.md#2026-10-15-prompt-gdn-fused-loop).
#include "builtins.h"
#include "step.h"

#define GR 4                    // sub-groups per work-group, splitting the rows
#define GROWS (GDN_K / GR)      // rows per sub-group
#define BLOCKS (GDN_V / 16)

// Groups (nvh * BLOCKS), GR x 16 work-items. Each group takes 16 columns.
// u rows hold [q | k | v], gb rows [g | beta]. Each head's k, v and beta have U updates in sequence.
// One query and log decay per token: decay only on the first update, read only after the last.
// raw[t][lv][c] receives the head's output before normalization, scaled by 1/sqrt(K).
REQD_SG __kernel void p_gdn_recur(__global const float *u, uint nch, __global const float *gb,
                                  __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                  __global const PromptPlan *runs, __global float *raw) {
  __global const PromptPlan *pp = runs + get_group_id(2);  // one launch for all the chunk's runs
  // [update % 2][S k or S q][sub-group][lane]
  __local float part[2][2][GR][16];
  const uint lv = get_group_id(0) / BLOCKS, cb = get_group_id(0) % BLOCKS, lane = sg_lane(), r = sg_id();
  const uint c = 16 * cb + lane, kh = lv % nkh, i0 = GROWS * r;
  __global float *s_col = S + pp->slot * slot_stride + ((ulong)lv * GDN_V + c) * GDN_K + i0;
  const uint n = pp->n * GDN_U;
  if (n == 0) return;
  u += (ulong)pp->row0 * nch;
  gb += (ulong)pp->row0 * (1 + GDN_U) * nvh;
  raw += (ulong)pp->row0 * nvh * GDN_V;
  float s[GROWS];
  for (uint i = 0; i < GROWS; i++) s[i] = s_col[i];
  const float scale = rsqrt((float)GDN_K);
  // Load two updates ahead.
  float qv[GROWS / 16], kv[GROWS / 16], v, ga, be;
#define GDN_LOAD(tt)                                                         \
  {                                                                          \
    uint token = (tt) / GDN_U, h = (tt) % GDN_U;                            \
    __global const float *row_ = u + (ulong)token * nch;                    \
    __global const float *gates = gb + (ulong)token * (1 + GDN_U) * nvh;    \
    for (uint b = 0; b < GROWS / 16; b++) {                                  \
      qv[b] = row_[kh * GDN_K + i0 + 16 * b + lane];                        \
      kv[b] = row_[(nkh + kh * GDN_U + h) * GDN_K + i0 + 16 * b + lane];    \
    }                                                                        \
    v = row_[(1 + GDN_U) * nkh * GDN_K + (lv * GDN_U + h) * GDN_V + c];    \
    ga = h ? 0.0f : gates[lv];                                              \
    be = gates[nvh + lv * GDN_U + h];                                       \
  }
  GDN_LOAD(0)
  float qn[GROWS / 16], kn[GROWS / 16], vn = v, dn = exp(ga), bn = be;
  for (uint b = 0; b < GROWS / 16; b++) qn[b] = qv[b], kn[b] = kv[b];
  GDN_LOAD(min(1u, n - 1))
  float sk = 0.0f;
  __attribute__((opencl_unroll_hint)) for (uint i = 0; i < GROWS; i++)
    sk += s[i] * dn * sub_group_broadcast(kn[i / 16], i % 16);
  part[0][0][r][lane] = sk;
  for (uint t = 0; t < n; t++) {
    float qc[GROWS / 16], kc[GROWS / 16], vc = vn, decay = dn, beta = bn;
    for (uint b = 0; b < GROWS / 16; b++) qc[b] = qn[b], kc[b] = kn[b];
    for (uint b = 0; b < GROWS / 16; b++) qn[b] = qv[b], kn[b] = kv[b];
    vn = v, dn = exp(ga), bn = be;
    GDN_LOAD(min(t + 2, n - 1))
    barrier(CLK_LOCAL_MEM_FENCE);
    // cur: this update's S k, then its S q. alt: the last update's S q, then the next update's S k.
    __local float (*cur)[GR][16] = part[t % 2], (*alt)[GR][16] = part[(t + 1) % 2];
    if (r == 0 && t > 0 && t % GDN_U == 0)
      raw[((ulong)(t / GDN_U - 1) * nvh + lv) * GDN_V + c] =
          ((alt[1][0][lane] + alt[1][1][lane]) + (alt[1][2][lane] + alt[1][3][lane])) * scale;
    float dj = beta * (vc - ((cur[0][0][lane] + cur[0][1][lane]) + (cur[0][2][lane] + cur[0][3][lane])));
    // S q for this update and S k for the next, two chains of adds in one loop.
    float out = 0.0f, skn = 0.0f;
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < GROWS; i++) {
      float si = s[i] * decay + sub_group_broadcast(kc[i / 16], i % 16) * dj;
      s[i] = si;
      out += si * sub_group_broadcast(qc[i / 16], i % 16);
      skn += si * dn * sub_group_broadcast(kn[i / 16], i % 16);
    }
    cur[1][r][lane] = out;
    alt[0][r][lane] = skn;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __local float (*last)[GR][16] = part[(n - 1) % 2];
  if (r == 0)
    raw[((ulong)(pp->n - 1) * nvh + lv) * GDN_V + c] =
        ((last[1][0][lane] + last[1][1][lane]) + (last[1][2][lane] + last[1][3][lane])) * scale;
  for (uint i = 0; i < GROWS; i++) s_col[i] = s[i];
}
