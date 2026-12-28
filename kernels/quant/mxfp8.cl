// MXFP8 [N,K] in runs order: N*K E4M3FN codes, then one UE8M0 byte per 32 codes.
// BF16 XMX inputs have a 64-byte aligned base. K is a multiple of 32.
#include "activation.h"
#include "mxfp8.h"
#include "xmx.h"

// Lane i holds 16 weights of output row n0+i in DPAS pair order.
// BF16 stores each scaled weight exactly: the input to the packer was BF16.
static inline int8 expand16(uchar16 codes, uchar scale) {
  return as_int8(convert_ushort16(as_uint16(e4m3fn_expand(codes, scale)) >> 16));
}

static inline void load_block(__global const uchar *w, uint N, uint K, uint n0, uint k,
                              int8 *first, int8 *second) {
  const uint n = n0 + sg_lane();
  const uchar scale = n < N ? w[(ulong)N * K + ((ulong)n * K + k) / 32] : (uchar)127;
  uint block[8];
  if (K % 64 == 0) {
    sg_load_cols16((__global const ushort *)w, K, N, K, k / 4, n0, block);
  } else {
    const uint8 data = n < N ? vload8(0, (__global const uint *)(w + (ulong)n * K + k)) : (uint8)0;
    vstore8(data, 0, block);
  }
  *first = expand16(as_uchar16(vload4(0, block)), scale);
  *second = expand16(as_uchar16(vload4(1, block)), scale);
}

static inline void store_value(__global float *y, __global ushort *yb, __global float *peer,
                               ulong i, uint mode, float value) {
  if (mode == 3u) value = softcapped_relu2(value);
  if (y) y[i] = value;
  if (yb) yb[i] = f32_to_bf16(value);
  if (peer) peer[i] = value;
}

// One group per 16 outputs, 1..8 subgroups taking equal numbers of K blocks.
// A single partition matches the prompt's accumulation order for draft replay.
REQD_SG __kernel void mv_mxfp8_ks(__global const uchar *w, uint N, uint K, __global const ushort *x,
                                   __global const uint *ntok, __global float *y, uint ldy,
                                   __global ushort *yb, __global float *peer, uint mode, uint ksplit) {
  __local float partial[8][8][16];
  const uint n0 = get_group_id(0) * 16, lane = sg_lane(), part = sg_id();
  const uint T = *ntok, width = K / ksplit;
  if (!T) return;
  float8 acc = (float8)0.0f;
  for (uint k = part * width; k < (part + 1) * width; k += 32) {
    int8 b0, b1;
    load_block(w, N, K, n0, k, &b0, &b1);
    acc = xmx_dpas_bf16(xmx_load_a8(x, K, T, k, 0), b0, acc);
    acc = xmx_dpas_bf16(xmx_load_a8(x, K, T, k + 16, 0), b1, acc);
  }
  for (uint t = 0; t < T; ++t) partial[part][t][lane] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint n = n0 + lane;
  if (part || n >= N) return;
  for (uint t = 0; t < T; ++t) {
    float sum = partial[0][t][lane];
    for (uint p = 1; p < ksplit; ++p) sum += partial[p][t][lane];
    store_value(y, yb, peer, (ulong)t * ldy + n, mode, sum);
  }
}

// Four subgroups cover 64 output rows. Reuse each decoded block over two 32-row loads.
REQD_SG __kernel void gemm_mxfp8(__global const uchar *w, uint N, uint K, __global const ushort *x,
                                  __global const uint *ntok, __global float *y, uint ldy,
                                  __global ushort *yb, __global float *peer, uint mode) {
  const uint n0 = get_group_id(0) * 64 + sg_id() * 16, t0 = get_group_id(1) * 64, T = *ntok;
  if (n0 >= N || t0 >= T) return;
  float8 acc[8] = {0};
  for (uint k = 0; k < K; k += 32) {
    int8 b0, b1;
    load_block(w, N, K, n0, k, &b0, &b1);
    __attribute__((opencl_unroll_hint)) for (uint block = 0; block < 2; ++block) {
      const uint row = t0 + 32 * block;
      if (row >= T) continue;
      ushort a0[32], a1[32];
      sg_load_rows32(x, K * 2, T, K * 2, k, row, a0);
      sg_load_rows32(x, K * 2, T, K * 2, k + 16, row, a1);
      __attribute__((opencl_unroll_hint)) for (uint tile = 0; tile < 4; ++tile) {
        const uint i = block * 4 + tile;
        acc[i] = xmx_dpas_bf16(as_short8(vload8(tile, a0)), b0, acc[i]);
        acc[i] = xmx_dpas_bf16(as_short8(vload8(tile, a1)), b1, acc[i]);
      }
    }
  }
  const uint n = n0 + sg_lane();
  if (n >= N) return;
  __attribute__((opencl_unroll_hint)) for (uint tile = 0; tile < 8; ++tile) {
    for (uint j = 0; j < 8; ++j) {
      const uint t = t0 + 8 * tile + j;
      if (t < T) store_value(y, yb, peer, (ulong)t * ldy + n, mode, acc[tile][j]);
    }
  }
}

// FP32 hidden states must not be rounded to BF16 before the product.
REQD_SG __kernel void matvec_mxfp8(__global const uchar *w, uint N, uint K, __global const float *x,
                                    uint T, __global float *y) {
  const uint n = get_group_id(0) * 4 + sg_id(), lane = sg_lane();
  if (n >= N) return;
  float sums[8] = {0};
  for (uint k = 0; k < K; k += 32) {
    const ulong i = (ulong)n * K + k;
    const uchar scale = w[(ulong)N * K + i / 32];
    const float a = e4m3fn_to_f32(w[i + lane], scale);
    const float b = e4m3fn_to_f32(w[i + lane + 16], scale);
    for (uint t = 0; t < T; ++t) {
      const ulong j = (ulong)t * K + k + lane;
      sums[t] = fma(x[j + 16], b, fma(x[j], a, sums[t]));
    }
  }
  for (uint t = 0; t < T; ++t) {
    const float sum = sg_sum(sums[t]);
    if (!lane) y[(ulong)t * N + n] = sum;
  }
}
