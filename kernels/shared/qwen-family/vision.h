// Qwen's patch projection and 2D RoPE (docs/spec/MODEL_VISION.md, sections 2 and 3).
#ifndef KERNELS_QWEN_FAMILY_VISION_H
#define KERNELS_QWEN_FAMILY_VISION_H

#include "qwen-family/vision_sizes.h"
#include "vit.h"

// A group shares a tile of RGB values. Neither the patch nor the full projection has to fit in local memory.
static inline void vision_embed(__global const uchar *pix, uint n, uint first, uint gh, uint gw, uint frames,
                                __global const float *wt, __global const float *bias, __global const float *pos_tab,
                                __global float *x, uint width, uint patch, uint grid, uint merge, __local float *p) {
  const uint p0 = V_EMB_PATCHES * get_group_id(0), li = get_local_id(0);
  const uint c0 = V_EMB_COLS * V_EMB_WI * get_group_id(1) + li;
  const uint np = min((uint)V_EMB_PATCHES, n - p0);
  float acc[V_EMB_COLS][V_EMB_PATCHES] = {0};
  for (uint f = 0; f < frames; f++) {
    __global const float *wf = wt + (ulong)f * patch * width;
    for (uint k0 = 0; k0 < patch; k0 += V_EMB_WI) {
      const uint nk = min((uint)V_EMB_WI, patch - k0);
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint j = 0; j < V_EMB_PATCHES; j++) {
        const ulong at = ((ulong)(p0 + j) * frames + f) * patch + k0 + li;
        p[j * V_EMB_WI + li] = j < np && li < nk ? ((float)pix[at] / 255.0f - V_PIX_MEAN) / V_PIX_STD : 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint k = 0; k < nk; k++)
        for (uint o = 0; o < V_EMB_COLS; o++) {
          const uint c = c0 + V_EMB_WI * o;
          if (c >= width) continue;
          const float w = wf[(ulong)(k0 + k) * width + c];
          for (uint j = 0; j < V_EMB_PATCHES; j++) acc[o][j] = fma(w, p[j * V_EMB_WI + k], acc[o][j]);
        }
    }
  }

  // Bilinear interpolation on the learned square grid, with aligned corners.
  for (uint j = 0; j < np; j++) {
    const uint2 rc = vit_patch_rc(first + p0 + j, gw, merge);
    const float fy = gh > 1 ? (float)rc.x * (grid - 1) / (float)(gh - 1) : 0.0f;
    const float fx = gw > 1 ? (float)rc.y * (grid - 1) / (float)(gw - 1) : 0.0f;
    const uint y0 = min((uint)fy, grid - 1), x0 = min((uint)fx, grid - 1);
    const uint y1 = min(y0 + 1, grid - 1), x1 = min(x0 + 1, grid - 1);
    const float dy = fy - (float)y0, dx = fx - (float)x0;
    __global const float *t00 = pos_tab + (ulong)(y0 * grid + x0) * width;
    __global const float *t01 = pos_tab + (ulong)(y0 * grid + x1) * width;
    __global const float *t10 = pos_tab + (ulong)(y1 * grid + x0) * width;
    __global const float *t11 = pos_tab + (ulong)(y1 * grid + x1) * width;
    for (uint o = 0; o < V_EMB_COLS; o++) {
      const uint c = c0 + V_EMB_WI * o;
      if (c >= width) continue;
      const float pe = (1.0f - dy) * (1.0f - dx) * t00[c] + (1.0f - dy) * dx * t01[c] + dy * (1.0f - dx) * t10[c] +
                       dy * dx * t11[c];
      x[(ulong)(p0 + j) * width + c] = acc[o][j] + bias[c] + pe;
    }
  }
}

// Each work-item turns one pair. Attention reads complete 16-value tiles, including the zero tail.
static inline void vision_qkv(__global const float *y, __global const float *bias, uint n, uint first, uint gw,
                              __global half *q, __global half *k, __global half *v, uint width, uint hd, uint merge) {
  const uint i = get_global_id(0), t = get_global_id(1);
  if (i >= width / 2 || t >= n) return;
  const uint rot = hd / 2, sec = rot / 2, stride = (hd + 15) / 16 * 16;
  const uint h = i / rot, j = i % rot;
  const uint2 rc = vit_patch_rc(first + t, gw, merge);
  const float p = (float)(j < sec ? rc.x : rc.y);
  const float theta = p * pow(10000.0f, -2.0f * (float)(j % sec) / (float)rot);
  const float cs = cos(theta), sn = sin(theta);
  __global const float *yr = y + (ulong)t * 3 * width;
  const ulong o = ((ulong)t * (width / hd) + h) * stride;
  for (uint part = 0; part < 3; part++) {
    const uint a = part * width + h * hd + j;
    const float x0 = yr[a] + bias[a], x1 = yr[a + rot] + bias[a + rot];
    __global half *dst = part == 0 ? q : part == 1 ? k : v;
    if (part < 2) {
      vstore_half(x0 * cs - x1 * sn, o + j, dst);
      vstore_half(x0 * sn + x1 * cs, o + j + rot, dst);
    } else {
      vstore_half(x0, o + j, dst);
      vstore_half(x1, o + j + rot, dst);
    }
    for (uint pad = hd + j; pad < stride; pad += rot) vstore_half(0.0f, o + pad, dst);
  }
}

#endif
