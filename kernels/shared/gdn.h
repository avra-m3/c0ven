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
#if GDN_K % (16 * GDN_PARTS)
#error "A lane must own whole float16 vectors"
#endif

static inline float gdn_sum4(float x) {
  x += sub_group_shuffle_xor(x, 1);
  return x + sub_group_shuffle_xor(x, 2);
}

// Transfer whole vectors, but accumulate each lane's elements in their original order.
static inline void gdn_load(__global const float *col, uint p, float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 16; m++) vstore16(vload16(m, col + GDN_PER * p), m, s);
}

static inline void gdn_store(__global float *col, uint p, const float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 16; m++) vstore16(vload16(m, s), m, col + GDN_PER * p);
}

static inline void gdn_local(__local const float *row, uint p, float v[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 16; m++) vstore16(vload16(m, row + GDN_PER * p), m, v);
}

// The same update for decode and commit: s <- s decay + k (beta (v - decay s . k)).
static inline void gdn_update(float s[GDN_PER], const float k[GDN_PER], float v, float decay, float beta) {
  float sk = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) sk += s[i] * decay * k[i];
  const float dj = beta * (v - gdn_sum4(sk));
  for (uint i = 0; i < GDN_PER; i++) s[i] = s[i] * decay + k[i] * dj;
}

static inline float gdn_step(float s[GDN_PER], uint p, __local const float *k, __local const float *q, float v,
                             float decay, float beta) {
  float key[GDN_PER], query[GDN_PER];
  gdn_local(k, p, key);
  gdn_update(s, key, v, decay, beta);
  gdn_local(q, p, query);
  float out = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) out += s[i] * query[i];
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
