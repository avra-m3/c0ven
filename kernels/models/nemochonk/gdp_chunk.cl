// GDP expands each prompt token to three updates. Only the last produces output.
#include "gdp_pack.h"
#include "wy_chunk.h"

// Grid: (nvh, ceil(3*rows / 64), 1), local: 128 (8 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdp_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nvh,
                                    uint total_steps, __global half *w16, __global half *u_wy, ulong wu_stride,
                                    __global half *kt16, __global float *gam, uint max_chunks) {
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - chunk0);
  const uint first = chunk0;
  __local WyScratch scratch;
  wy_prepare(u16, nch, gb, nvh, nvh, first, len, get_group_id(1), w16, u_wy, wu_stride, kt16, gam, max_chunks, &scratch);
}

// Grid: (nvh, GDN_V / 32, 1), local: 64 (4 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdp_state_recur(__global const half *u16, uint nch, __global const half *w16,
                                        __global half *u_wy, ulong wu_stride, __global float *S, uint nvh,
                                        uint total_steps, __global half *raw16, __global const half *kt16,
                                        __global const float *gam, uint max_chunks) {
  __local float red[2][4][32][16];
  wy_recur(u16, nch, w16, u_wy, wu_stride, S, nvh, nvh, 0, total_steps, 0, raw16, kt16, gam, max_chunks, red);
}

// Grid: (nvh, ceil(3*rows / 64), 1), local: 64 (4 sub-groups x 16 lanes).
// Writes FP32 raw[token][h][0..63] for each step with step % 3 == 2.
REQD_SG __kernel void p_gdp_intra_raw(__global const half *u16, uint nch, __global const float *gb,
                                      __global const half *u_wy, ulong wu_stride, uint nvh, uint total_steps,
                                      __global const half *raw16, __global float *raw) {
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= total_steps) return;
  const uint len = min((uint)GDN_CHUNK, total_steps - chunk0);
  const uint first = chunk0;
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float exp_g[GDN_CHUNK];
  exp_g[lid] = (lid < len) ? exp(gb[(ulong)(first + lid) * 2 * nvh + h]) : 1.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint pass = 0; pass < 2; pass++) {
    const uint rb_idx = pass ? (7 - sg) : sg;
    const uint r_sg = rb_idx * 8;
    if (r_sg >= len) continue;
    float8 out[GDN_V / 16];
    wy_intra(u16, nch, u_wy, wu_stride, nvh, nvh, first, len, raw16, exp_g, r_sg, out);
    for (uint m = 0; m < 8; ++m) {
      const uint step = first + r_sg + m;
      if (step < total_steps && step % GDN_U == GDN_U - 1) {
        __global float *dst = raw + ((ulong)(step / GDN_U) * nvh + h) * GDN_V;
        for (uint c = 0; c < GDN_V / 16; ++c) dst[c * 16 + lane] = out[c][m];
      }
    }
  }
}
