// Sparse prompt attention on Xe-HPG for Flash-Next.
#include "qwen-family/prompt_attn_common.h"
#include "qwen-family/prompt_attn_hpg.h"

REQD_XMX_SG __kernel void p_attn_xmx(__global const half *qt, __global const float *Q, __global const half *kh,
                                     __global const half *vh, uint nq, uint hp, uint nkv,
                                     __global const uint *cells_all, __global const uint *ncells,
                                     __global const PromptPlan *pp, __global half *o16) {
  __local float pair_ml[16][2][2][8];
  __local float pair_o[16][4][8][8];
  p_attn_xmx_hpg_impl(qt, Q, kh, vh, nq, hp, nkv, cells_all, ncells, pp, o16, pair_ml, pair_o);
}
