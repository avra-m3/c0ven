// FP32 DeltaNet decode. Four neighbouring lanes hold one value column by key row.
// Each lane sums its rows in order, then xor shuffles give all four lanes identical bits.
#pragma once
#include "builtins.h"

#define GDN_PARTS 4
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

// One Householder update (2.5): s <- s decay + k (beta (v - decay s . k)), returning s . q.
// Window commits replay the same operation as decode.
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
