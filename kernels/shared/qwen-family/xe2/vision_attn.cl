// Vision attention kernel (docs/spec/MODEL_VISION.md, section 3.2) for Xe2 16-lane XMX units.
#include "builtins.h"
#include "qwen-family/vision_sizes.h"

#define VIT_ATTN_TILES V_ATTN_TILES
#include "vit.h"

REQD_SG __kernel void v_attn(__global const half *q, uint nq, __global const half *k, __global const half *v,
                             uint npos, float scale, __global ushort *o, uint hd) {
  vit_attn_xmx(q, nq, k, v, npos, scale, o, hd);
}
