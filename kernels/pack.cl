#include "builtins.h"

#include "xmx.h"

static inline uint pk_pair(__global const ushort *m, size_t at) { return *(__global const uint *)&m[at]; }

REQD_XMX_SG __kernel void pack_b(
    __global const ushort *restrict M, uint rows, uint K, uint ksteps, __global uint *restrict out) {
  const uint kb = get_group_id(0) * XMX_LANES + get_sub_group_id();
  if (kb >= ksteps) return;
  const uint rg = get_group_id(1), lane = get_sub_group_local_id(), r = rg * XMX_LANES + lane;
  uint w[8];
#pragma unroll
  for (uint c = 0; c < 8; c++) w[c] = r < rows ? pk_pair(M, (size_t)r * K + kb * 16 + 2 * c) : 0u;
  intel_sub_group_block_write8(out + ((size_t)rg * ksteps + kb) * 64,
                               as_uint8((int8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])));
}

REQD_XMX_SG __kernel void pack_a(
    __global const ushort *restrict M, uint rows, uint K, uint ldx, uint ksteps, __global const uint *restrict ntok,
    __global uint *restrict out) {
  const uint kb = get_group_id(0) * XMX_LANES + get_sub_group_id();
  const uint tg = get_group_id(1);
  const uint T = min(*ntok, rows);
  if (kb >= ksteps || tg * XMX_LANES >= T) return;
  const uint lane = get_sub_group_local_id();
  uint w[8];
#pragma unroll
  for (uint c = 0; c < 8; c++) {
    const uint r = tg * XMX_LANES + c;
    w[c] = r < T ? pk_pair(M, (size_t)r * ldx + kb * 16 + 2 * lane) : 0u;
  }
  intel_sub_group_block_write8(out + ((size_t)tg * ksteps + kb) * 64,
                               as_uint8((int8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])));
}
