// Image attention on Xe-HPG for Qwen4-35B-A3B.
#include "qwen-family/vision_attn_hpg.h"

REQD_XMX_SG __kernel void v_attn(__global const half *q, uint nq, __global const half *k, __global const half *v,
                                 uint npos, float scale, __global ushort *o, uint hd) {
  v_attn_hpg_impl(q, nq, k, v, npos, scale, o, hd);
}
