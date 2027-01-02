// WY for eight-lane XMX. Chunks contain up to 64 updates, including chunks split inside a token.
#include "xmx.h"

static inline int8 gdp_a(__global const half *a, uint stride, uint rows, uint k, uint r) {
  return xmx_load_a8((__global const ushort *)a, stride, rows, k, r);
}

// A lane owns one column of a strided B tile. Half pairs occupy the low and high halves of each word.
static inline int8 gdp_b(__global const half *b, uint stride, uint rows, uint k, __local const float *scale) {
  half16 col = 0;
  for (uint i = 0; i < 16 && k + i < rows; ++i) {
    const half v = b[(k + i) * stride];
    col[i] = scale ? convert_half(convert_float(v) * scale[k + i]) : v;
  }
  return as_int8(col);
}

static inline float8 gdp_dot(__global const half *a, __global const half *b, uint stride, uint rows, uint r, uint j) {
  float8 acc = 0;
  for (uint d = 0; d < GDN_K; d += 16) {
    const int8 col = j < rows ? as_int8(vload16(0, b + j * stride + d)) : (int8)0;
    acc = xmx_dpas_f16_first(gdp_a(a, stride, rows, d, r), col, acc);
  }
  return acc;
}

REQD_XMX_SG __kernel void p_gdp_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nvh,
                                        uint total_steps, __global half *w16, __global half *u_wy, ulong wu_stride,
                                        __global half *kt16, __global float *gam, uint max_chunks) {
  const uint h = get_group_id(0), chunk = get_group_id(1), first = chunk * GDN_CHUNK;
  if (first >= total_steps) return;
  const uint n = min((uint)GDN_CHUNK, total_steps - first), id = get_local_id(0);
  const ulong index = (ulong)h * max_chunks + chunk;
  __global const half *keys = u16 + (ulong)first * nch + (nvh + h) * GDN_K;
  __global const half *values = u16 + (ulong)first * nch + 2 * nvh * GDN_K + h * GDN_V;
  __global float *growth = gam + index * 2 * GDN_CHUNK;
  __local float decay[64], beta[64], bw[64], lower[64][65], inverse[64][65];
  if (id < n) {
    decay[id] = exp(gb[(ulong)(first + id) * 2 * nvh + h]);
    beta[id] = gb[(ulong)(first + id) * 2 * nvh + nvh + h];
  }
  for (uint i = 0; i < 64; ++i)
    kt16[(index * GDN_K + id) * 64 + i] = i < n ? keys[i * nch + id] : 0.0h;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (id < n) {
    float prefix = 1, suffix = 1;
    for (uint i = 0; i <= id; ++i) prefix *= decay[i];
    for (uint i = id + 1; i < n; ++i) suffix *= decay[i];
    growth[id] = prefix;
    growth[64 + id] = suffix;
    bw[id] = prefix * beta[id];
  }
  const uint r = (sg_id() % 8) * 8;
  for (uint block = (sg_id() / 8) * 8; block <= r && r < n; block += 16) {
    const uint j = block + sg_lane();
    const float8 dot = gdp_dot(keys, keys, nch, n, r, j);
    float p = 1;
    for (uint k = j + 1; k < r && k < n; ++k) p *= decay[k];
    for (uint i = 0; i < 8 && r + i < n; ++i) {
      const uint row = r + i;
      if (j < row) {
        p *= decay[row];
        lower[row][j] = dot[i] * p * beta[row];
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Forward substitution by column. Xe-HPG has no TF32 matrix product.
  if (id < 64)
    for (uint i = 0; i < 64; ++i) {
      float val = i == id ? 1.f : 0.f;
      if (i < n)
        for (uint j = id; j < i; ++j) val -= lower[i][j] * inverse[j][id];
      inverse[i][id] = val;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Each sub-group takes one quarter of the columns in a short row tile and its long partner.
  for (uint pass = 0; pass < 2; ++pass) {
    const uint tile = sg_id() % 4, row = 8 * (pass ? 7 - tile : tile);
    if (row >= n) continue;
    for (uint c = sg_id() / 4 * 8 + sg_lane(); c < GDN_K + GDN_V; c += 32) {
      const bool w = c < GDN_K;
      const uint d = w ? c : c - GDN_K, width = w ? GDN_K : GDN_V;
      float8 acc = 0;
      for (uint k = 0; k <= row; k += 16) {
        int8 a;
        for (uint i = 0; i < 8; ++i)
          a[i] = as_int(convert_half2(vload2(sg_lane(), inverse[row + i] + k)));
        const int8 b = gdp_b((w ? keys : values) + d, nch, n, k, w ? bw : beta);
        acc = xmx_dpas_f16_first(a, b, acc);
      }
      for (uint i = 0; i < 8 && row + i < n; ++i)
        (w ? w16 : u_wy)[((ulong)h * wu_stride + first + row + i) * width + d] = convert_half(acc[i]);
    }
  }
}

// Each work-group owns 32 value columns. The two row partitions read the same incoming state
// before either updates it, so the last incomplete chunk also carries the correct state forward.
REQD_XMX_SG __kernel void p_gdp_state_recur(__global const half *u16, uint nch, __global const half *w16,
                                            __global half *u_wy, ulong wu_stride, __global float *S, uint nvh,
                                            uint total_steps, __global half *raw16, __global const half *kt16,
                                            __global const float *gam, uint max_chunks) {
  const uint h = get_group_id(0), c = get_group_id(1) * 32 + get_local_id(0) % 32;
  __global float *state = S + ((ulong)h * GDN_V + c) * GDN_K;
  __local float suffix[64];
  const uint part = sg_id() / 4;
  for (uint t = 0; t < total_steps; t += GDN_CHUNK) {
    const uint n = min((uint)GDN_CHUNK, total_steps - t);
    const ulong index = (ulong)h * max_chunks + t / 64;
    __global const half *q = u16 + (ulong)t * nch + h * GDN_K;
    __global const half *w = w16 + ((ulong)h * wu_stride + t) * GDN_K;
    __global half *u = u_wy + ((ulong)h * wu_stride + t) * GDN_V + c;
    __global const float *growth = gam + index * 128;
    suffix[get_local_id(0)] = get_local_id(0) < n ? growth[64 + get_local_id(0)] : 0.f;
    for (uint r = part * 8; r < n; r += 16) {
      float8 ws = 0, qs = 0;
      for (uint d = 0; d < GDN_K; d += 16) {
        const int8 b = as_int8(convert_half16(vload16(0, state + d)));
        ws = xmx_dpas_f16_first(gdp_a(w, GDN_K, n, d, r), b, ws);
        qs = xmx_dpas_f16_first(gdp_a(q, nch, n, d, r), b, qs);
      }
      for (uint i = 0; i < 8 && r + i < n; ++i) {
        u[(r + i) * GDN_V] = convert_half(convert_float(u[(r + i) * GDN_V]) - ws[i]);
        raw16[((ulong)(t + r + i) * nvh + h) * GDN_V + c] = convert_half(growth[r + i] * qs[i]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    for (uint d = part * 8; d < GDN_K; d += 16) {
      float8 acc = vload8(0, state + d) * growth[n - 1];
      for (uint k = 0; k < n; k += 16) {
        const int8 a = gdp_a(kt16 + index * GDN_K * 64, 64, GDN_K, k, d);
        acc = xmx_dpas_f16_first(a, gdp_b(u, GDN_V, n, k, suffix), acc);
      }
      vstore8(acc, 0, state + d);
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  }
}

REQD_XMX_SG __kernel void p_gdp_intra_raw(__global const half *u16, uint nch, __global const float *gb,
                                          __global const half *u_wy, ulong wu_stride, uint nvh, uint total_steps,
                                          __global const half *raw16, __global float *raw) {
  const uint h = get_group_id(0), first = get_group_id(1) * 64;
  if (first >= total_steps) return;
  const uint n = min(64u, total_steps - first), r = sg_id() * 8, id = get_local_id(0);
  __local float decay[64];
  __local half scores[64][66];
  if (id < n) decay[id] = exp(gb[(ulong)(first + id) * 2 * nvh + h]);
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const half *q = u16 + (ulong)first * nch + h * GDN_K;
  __global const half *delta = u_wy + ((ulong)h * wu_stride + first) * GDN_V;
  // Include the full last 16-column tile: DPAS reads the zeros above its diagonal.
  for (uint block = 0; r < n && block <= (r | 15u); block += 8) {
    const uint j = block + sg_lane();
    const float8 dot = gdp_dot(q, q + nvh * GDN_K, nch, n, r, j);
    float p = 1;
    for (uint k = j + 1; k < r; ++k) p *= decay[k];
    for (uint i = 0; i < 8; ++i) {
      if (j < r + i && r + i < n) p *= decay[r + i];
      scores[r + i][j] = j <= r + i ? convert_half(dot[i] * p) : 0.0h;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint pass = 0; pass < 2; ++pass) {
    const uint tile = sg_id() % 4, row = 8 * (pass ? 7 - tile : tile);
    if (row >= n) continue;
    for (uint c = sg_id() / 4 * 8 + sg_lane(); c < GDN_V; c += 16) {
      float8 acc = 0;
      for (uint k = 0; k <= row; k += 16) {
        int8 a;
        for (uint i = 0; i < 8; ++i)
          a[i] = as_int(vload2(sg_lane(), scores[row + i] + k));
        acc = xmx_dpas_f16_first(a, gdp_b(delta + c, GDN_V, n, k, 0), acc);
      }
      for (uint i = 0; i < 8 && row + i < n; ++i) {
        const uint step = first + row + i;
        if (step % GDN_U == GDN_U - 1) {
          const float prev = convert_float(raw16[((ulong)step * nvh + h) * GDN_V + c]);
          raw[((ulong)(step / GDN_U) * nvh + h) * GDN_V + c] = (prev + acc[i]) * rsqrt((float)GDN_K);
        }
      }
    }
  }
}
