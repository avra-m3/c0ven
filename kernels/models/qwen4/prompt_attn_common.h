// Prompt attention and indexer kernel entry points for both Xe2 and Xe-HPG. The shared arithmetic lives in
// kernels/shared/qwen-family/prompt_attn_common.h.
#include "qwen-family/prompt_attn_common.h"

REQD_SG __kernel void p_attn_rows(__global const float *Q, __global const uchar *kc, __global const uchar *vc,
                                  __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells_all,
                                  __global const uint *ncells, __global const PromptPlan *runs, __global float *part,
                                  __global const uchar *hk, __global const uchar *hv) {
  // Streamed (hk, hv given): the cells are read in place from the host copy, which holds every page; the 8-bit
  // cache then holds only the resident pages, and a page index into it would read past its end.
  __local float q[ATT_GQA][Q_ATT_D], p[ATT_GQA][Q_ATT_SPLIT];
  __local uint cl[Q_ATT_SPLIT];
  p_attn_rows_impl(Q, kc, vc, pt, npp, nq, nkv, cells_all, ncells, runs, part, hk, hv, false, q, p, cl);
}

// Staged KV streaming variant: hk and hv hold the gathered cells for short row y sequentially at [y * Q_IDX_CELLS + i].
REQD_SG __kernel void p_attn_rows_staged(__global const float *Q, __global const uchar *kc, __global const uchar *vc,
                                         __global const uint *pt, uint npp, uint nq, uint nkv,
                                         __global const uint *cells_all, __global const uint *ncells,
                                         __global const PromptPlan *runs, __global float *part,
                                         __global const uchar *hk, __global const uchar *hv) {
  __local float q[ATT_GQA][Q_ATT_D], p[ATT_GQA][Q_ATT_SPLIT];
  __local uint cl[Q_ATT_SPLIT];
  p_attn_rows_impl(Q, kc, vc, pt, npp, nq, nkv, cells_all, ncells, runs, part, hk, hv, true, q, p, cl);
}

// p_attn_rows' splits combined in order, then the output gate, into o16 as the long runs' kernels write it. Groups
// (nq, PROMPT_MAX_RUNS PROMPT_SHORT_RUN), 256.
REQD_SG __kernel void p_attn_rows_merge(__global const float *Q, uint nq, __global const uint *ncells,
                                        __global const PromptPlan *runs, __global const float *part, __global half *o16) {
  p_attn_rows_merge_impl(Q, nq, ncells, runs, part, o16);
}

REQD_XMX_SG __kernel void p_idx_score_xmx(__global const ushort *qh, __global const ushort *ql, __global const half *kh,
                                          __global const half *kl, __global const uint *pt, uint npp, uint nb_max,
                                          __global const PromptPlan *runs, __global float *scores, uint c, uint C) {
  p_idx_score_xmx_impl(qh, ql, kh, kl, pt, npp, nb_max, runs, scores, c, C);
}
