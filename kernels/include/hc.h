// Hyper-connections. A row is [streams][width]. Dynamic gates are value-major;
// static readers and writers have one logit per stream, shared by all rows.
#pragma once
#include "builtins.h"

// Sum over the work-group (at most 1024 work-items, sub-groups of 16). red has 64 floats.
static inline float wg_sum(float v, __local float *red) {
  v = sg_sum(v);
  uint nsg = get_num_sub_groups();
  if (sg_lane() == 0) red[sg_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = 0.0f;
  for (uint i = 0; i < nsg; i++) t += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return t;
}

static inline float hc_rms(float ss, uint width, float eps, __local float *red) {
  return rsqrt(wg_sum(ss, red) / (float)width + eps);
}

static inline ulong hc_source(uint row, uint width, uint i) { return (ulong)row * width + i % width; }
static inline float hc_round(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static inline float hc_gate(float x) { return 1.0f / (1.0f + exp(-x)); }

// Static weights and residuals round at the BF16 tensor boundaries. Dynamic mixing averages
// the normalized streams; static mixing sums the streams before normalization.
static inline float hc_read(uint streams, uint width, uint i, __global const float *n, __global const float *a,
                            __global const ushort *R, __global const ushort *reader) {
  float sum = 0.0f;
  for (uint s = 0; s < streams; s++) {
    float x = n ? n[s * width + i] : bf16_to_f32(R[s * width + i]);
    float g = a ? hc_gate(a[i * streams + s]) : hc_round(hc_gate(bf16_to_f32(reader[s])));
    sum += x * g;
  }
  return a ? sum / streams : sum;
}

static inline float hc_gain(float logit, uint streams) { return 2.0f * hc_gate(logit / streams); }

static inline float hc_update(float x, float y, float gain, __global const ushort *retention, float max_forget,
                              uint s) {
  if (retention) {
    float keep = hc_round(1.0f - max_forget * hc_gate(-bf16_to_f32(retention[s])));
    x = hc_round(x * keep);
    gain = hc_round(gain);
  }
  return x + gain * y;
}

static inline void hc_write(uint streams, uint width, uint i, float y, __global float *r, __global const float *inj,
                             __global ushort *rb, __global const ushort *writer, __global const ushort *retention,
                             float max_forget) {
  for (uint s = 0; s < streams; s++) {
    uint j = s * width + i;
    float gain = inj ? hc_gain(inj[s], streams) : hc_gain(bf16_to_f32(writer[s]), 1);
    float x = hc_update(r ? r[j] : bf16_to_f32(rb[j]), y, gain, retention, max_forget, s);
    if (r) r[j] = x;
    else rb[j] = f32_to_bf16(x);
  }
}
