// FP32 Gated DeltaNet decode arithmetic shared by model kernels.
// The includer defines GDN_K (key head width) and GDN_PARTS (lanes per value column). A value column is GDN_PARTS
// neighbouring lanes of one sub-group; each lane holds GDN_PER of its state rows. Sums over the column are each
// lane's rows in order, then the lanes' parts by xor shuffles, which give all lanes the same bits.
#ifndef KERNELS_SHARED_GDN_H
#define KERNELS_SHARED_GDN_H

#include "builtins.h"

#ifndef GDN_K
#error "define GDN_K before including kernels/shared/gdn.h"
#endif
#ifndef GDN_PARTS
#error "define GDN_PARTS before including kernels/shared/gdn.h"
#endif
#if GDN_PARTS != 4
#error "gdn_sum4 sums four lane parts"
#endif
#define GDN_PER (GDN_K / GDN_PARTS)

static inline float gdn_sum4(float x) {
  x += sub_group_shuffle_xor(x, 1);
  return x + sub_group_shuffle_xor(x, 2);
}

static inline void gdn_load(__global const float *col, uint p, float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 4; m++) {
    float4 v = vload4(m, col + GDN_PER * p);
    s[4 * m] = v.x, s[4 * m + 1] = v.y, s[4 * m + 2] = v.z, s[4 * m + 3] = v.w;
  }
}

static inline void gdn_store(__global float *col, uint p, const float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 4; m++)
    vstore4((float4)(s[4 * m], s[4 * m + 1], s[4 * m + 2], s[4 * m + 3]), m, col + GDN_PER * p);
}

// One row's step of the recurrence (2.5) on a lane's part of column j: s <- s decay + k (beta (v - decay s . k)),
// returning s . q. The commit replays it, so both use this one function.
static inline float gdn_step(float s[GDN_PER], uint p, __local const float *k, __local const float *q, float v,
                             float decay, float beta) {
  float sk = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) sk += s[i] * decay * k[GDN_PER * p + i];
  sk = gdn_sum4(sk);
  float dj = beta * (v - sk);
  float out = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) {
    s[i] = s[i] * decay + k[GDN_PER * p + i] * dj;
    out += s[i] * q[GDN_PER * p + i];
  }
  return gdn_sum4(out);
}

static inline float gdn_conv4(float4 k, float4 x) {
  float acc = k.x * x.x;
  acc += k.y * x.y;
  acc += k.z * x.z;
  acc += k.w * x.w;
  return acc;
}

#endif
