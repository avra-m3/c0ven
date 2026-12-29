// Scalar sub-group block-read twin of hc_up_mix_xmx for Xe-HPG; supports Q_HC == 4 and Q_HC_LR a multiple of 64.
#ifndef KERNELS_QWEN_FAMILY_HC_UP_MIX_HPG_H
#define KERNELS_QWEN_FAMILY_HC_UP_MIX_HPG_H

#if Q_HC_LR % 64 != 0
#error "hc_up_mix_hpg requires Q_HC_LR to be a multiple of 64"
#endif
#if Q_HC != 4
#error "hc_up_mix_hpg sums four streams per value (Q_HC_MEAN is 1 / 4)"
#endif
#if Q_EMBD % 32 != 0
#error "hc_up_mix_hpg covers 32 of the Q_EMBD values per work-group"
#endif

// Eight-row tiles bound local memory at ~10 KiB for Q_HC_LR=320 so multiple work-groups remain resident.
#define UP_TILE 8

// Same 7-argument contract as hc_up_mix_xmx. Groups (Q_HC_DIM / 128), 256 (16 sub-groups of 16 lanes).
REQD_SG __kernel void hc_up_mix_hpg(__global const ushort *W, __global const ushort *lrb, __global const float *n,
                                    __global const StepPlan *plan, __global float *x, __global uchar *xa,
                                    __global ushort *xb) {
  __local uint lru[UP_TILE][Q_HC_LR / 2];
  __local float ns[UP_TILE][Q_HC][32];
  __local float xs[UP_TILE][32];
  const uint g = get_group_id(0), sg = sg_id(), nsg = get_num_sub_groups(), lane = sg_lane();
  const uint lid = get_local_id(0), lsz = get_local_size(0), ntok = plan->nrows, per_sg = 32u / nsg;
  for (uint t0 = 0; t0 < ntok; t0 += UP_TILE) {
    const uint tm = min((uint)UP_TILE, ntok - t0);
    const uint total = tm * (Q_HC_LR / 2);
    __global const uint *src = (__global const uint *)(lrb + (ulong)t0 * Q_HC_LR);
    for (uint idx = lid; idx < total; idx += lsz) lru[idx / (Q_HC_LR / 2)][idx % (Q_HC_LR / 2)] = src[idx];
    const uint ntotal = tm * Q_HC * 32u;
    for (uint idx = lid; idx < ntotal; idx += lsz) {
      const uint ms = idx >> 5, j = idx & 31u, m = ms / Q_HC, s = ms % Q_HC;
      ns[m][s][j] = n[(ulong)(t0 + m) * Q_HC_DIM + (ulong)s * Q_EMBD + g * 32u + j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint vi = 0; vi < per_sg; vi++) {
      const uint local_i = sg * per_sg + vi;
      const uint i = g * 32u + local_i;
      for (uint s = 0; s < Q_HC; s++) {
        __global const ushort *wrow = W + ((ulong)i * Q_HC + s) * Q_HC_LR;
        float a[UP_TILE];
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) a[m] = 0.0f;
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k + 128 <= Q_HC_LR; k += 128) {
          const uint4 wv = intel_sub_group_block_read4((__global const uint *)(wrow + k));
          const float f0 = as_float(wv.s0 << 16), f1 = as_float(wv.s0 & 0xffff0000u);
          const float f2 = as_float(wv.s1 << 16), f3 = as_float(wv.s1 & 0xffff0000u);
          const float f4 = as_float(wv.s2 << 16), f5 = as_float(wv.s2 & 0xffff0000u);
          const float f6 = as_float(wv.s3 << 16), f7 = as_float(wv.s3 & 0xffff0000u);
          const uint ko = k / 2;
          __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
            if (m >= tm) break;
            __local const uint *lm = lru[m];
            const uint u0 = lm[ko + lane], u1 = lm[ko + 16 + lane];
            const uint u2 = lm[ko + 32 + lane], u3 = lm[ko + 48 + lane];
            const float p0 = fma(f0, as_float(u0 << 16), f1 * as_float(u0 & 0xffff0000u));
            const float p1 = fma(f2, as_float(u1 << 16), f3 * as_float(u1 & 0xffff0000u));
            const float p2 = fma(f4, as_float(u2 << 16), f5 * as_float(u2 & 0xffff0000u));
            const float p3 = fma(f6, as_float(u3 << 16), f7 * as_float(u3 & 0xffff0000u));
            a[m] += (p0 + p1) + (p2 + p3);
          }
        }
#if (Q_HC_LR % 128) == 64
        {
          const uint k = Q_HC_LR - 64;
          const uint2 wv = intel_sub_group_block_read2((__global const uint *)(wrow + k));
          const float f0 = as_float(wv.s0 << 16), f1 = as_float(wv.s0 & 0xffff0000u);
          const float f2 = as_float(wv.s1 << 16), f3 = as_float(wv.s1 & 0xffff0000u);
          const uint ko = k / 2;
          __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
            if (m >= tm) break;
            __local const uint *lm = lru[m];
            const uint u0 = lm[ko + lane], u1 = lm[ko + 16 + lane];
            const float p0 = fma(f0, as_float(u0 << 16), f1 * as_float(u0 & 0xffff0000u));
            const float p1 = fma(f2, as_float(u1 << 16), f3 * as_float(u1 & 0xffff0000u));
            a[m] += p0 + p1;
          }
        }
#endif
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
          if (m >= tm) break;
          const float av = sg_sum(a[m]);
          if (lane == 0) {
            const float term = ns[m][s][local_i] * sigmoid(av);
            xs[m][local_i] = s == 0 ? term : xs[m][local_i] + term;
          }
        }
      }
      if (lane == 0) {
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
          if (m >= tm) break;
          const float out_v = xs[m][local_i] * Q_HC_MEAN;
          const uint row = t0 + m;
          x[(ulong)row * Q_EMBD + i] = out_v;
          xb[(ulong)row * Q_EMBD + i] = f32_to_bf16(out_v);
          xs[m][local_i] = out_v;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint m = sg; m < tm; m += nsg)
      a8_store(vload2(lane, xs[m]), xa + (ulong)(t0 + m) * (Q_EMBD + Q_EMBD / 8), Q_EMBD, g);
    if (t0 + UP_TILE < ntok) barrier(CLK_LOCAL_MEM_FENCE);
  }
}

#undef UP_TILE

#endif
