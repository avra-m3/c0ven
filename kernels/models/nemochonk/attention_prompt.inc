// Paged sparse BF16 prompt attention on Xe2.
// p_attn_xmx splits the 256 head dimensions across two sub-groups sharing Q in SLM (32 KiB per
// work-group) and runs two-pass softmax to round probabilities to BF16 before P*V.
// p_attn_fp32 stages Q in SLM (64 KiB per work-group) and accumulates P*V in FP32.
#ifdef ATT_BF16

#ifdef ATT_TWO_PASS
static inline short8 nano_pack_bf16(float8 x) {
  return as_short8((ushort8)(f32_to_bf16(x.s0), f32_to_bf16(x.s1), f32_to_bf16(x.s2), f32_to_bf16(x.s3),
                             f32_to_bf16(x.s4), f32_to_bf16(x.s5), f32_to_bf16(x.s6), f32_to_bf16(x.s7)));
}

// Launch: groups (1, ceil(rows / (8 / (h / 8))), 1), local 256 (16 SGs = 8 D-half pairs).
REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void p_attn_xmx(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                         __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells_all,
                         __global const uint *ncells, __global const PromptPlan *pp, __global ushort *o16,
                         uint npp, uint height,
                          __global const ushort *host_k, __global const ushort *host_v, uint resident) {
  __local ushort qs_pair[8][16 * 128]; // 32 KiB SLM total (8 pairs x 4 KiB)
  const uint sg = get_sub_group_id(), pair = sg >> 1, d_half = sg & 1u, lane = sg_lane();
  const uint hg = hp / 8u, rows = 8u / hg;
  const uint t = rows * get_group_id(1) + pair / hg, h0 = 8u * (pair % hg);
  const bool active = (t < pp->n);
  const ulong r0 = pp->row0;
  const uint c = h0 / ATT_SLOTS, hk0 = h0 % ATT_SLOTS;
  const uint n = active ? ncells[r0 + t] : 0u;
  __local ushort *qs = qs_pair[pair];

  if (active && d_half == 0u) {
    __global const ushort *q = qt + (r0 + t) * ATT_D * hp + h0;
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16u; k++)
      sg_write_local_us8(qs + 128u * k, as_ushort8(vload8(0, q + (ulong)(16u * k + lane) * hp)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!active || n == 0u) return;

  const uint pitch = nkv * ATT_D * 2u, d_base = d_half * 128u;
  __global const ushort *vb = vh + c * ATT_D;
  __global const uint *cells = cells_all + (r0 + t) * ATT_CELLS;

  float8 o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;
  float8 mrow = (float8)(-INFINITY), lrow = (float8)0.0f, denom = (float8)1.0f;

  for (uint pass = 0; pass < 2; pass++) {
    if (pass == 1u) {
      for (uint x = 1; x < 16; x *= 2) lrow += intel_sub_group_shuffle_xor(lrow, x);
      denom = lrow;
    }
    for (uint i0 = 0; i0 < n; i0 += 32u) {
      uint cell[2], g0[2][4];
      bool valid[2], runs[2], whole[2];
      float8 s[2];
      __attribute__((opencl_unroll_hint)) for (uint u = 0; u < 2; u++) {
        valid[u] = i0 + 16u * u + lane < n;
        uint cid = cells[valid[u] ? i0 + 16u * u + lane : i0];
        cell[u] = kv_cell(kv_page(pt, npp, pp->slot, cid), cid);
      }
      const uint first = sub_group_broadcast(cell[0], 0);
      __attribute__((opencl_unroll_hint)) for (uint u = 0; u < 2; u++) {
        cell[u] = valid[u] ? cell[u] : first;
        if (pass == 1u) {
          runs[u] = sub_group_all(valid[u] && cell[u] < resident);
          __attribute__((opencl_unroll_hint)) for (uint g = 0; g < 4; g++) {
            g0[u][g] = sub_group_broadcast(cell[u], 4u * g);
            runs[u] = runs[u] && sub_group_broadcast(cell[u], 4u * g + 1u) == g0[u][g] + 1u &&
                      sub_group_broadcast(cell[u], 4u * g + 2u) == g0[u][g] + 2u &&
                      sub_group_broadcast(cell[u], 4u * g + 3u) == g0[u][g] + 3u;
          }
          whole[u] = runs[u] && sub_group_all(cell[u] == g0[u][0] + lane);
        }
        __global const uint *kr = (__global const uint *)(nano_kv(kh, host_k, resident, cell[u]) + c * ATT_D);
        float8 s0 = 0, s1 = 0;
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16u; k += 4) {
          int8 b0 = as_int8(vload8(0, kr + 8u * (k + 0)));
          int8 b1 = as_int8(vload8(0, kr + 8u * (k + 1)));
          int8 b2 = as_int8(vload8(0, kr + 8u * (k + 2)));
          int8 b3 = as_int8(vload8(0, kr + 8u * (k + 3)));
          s0 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 0))), b0, s0);
          s1 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 1))), b1, s1);
          s0 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 2))), b2, s0);
          s1 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 3))), b3, s1);
        }
        s[u] = valid[u] ? (s0 + s1) * (1.0f / 16.0f) : (float8)(-INFINITY);
      }
      if (pass == 0u) {
        const float8 bm = fmax(s[0], s[1]);
        const float8 bmax = (float8)(sub_group_reduce_max(bm.s0), sub_group_reduce_max(bm.s1),
                                     sub_group_reduce_max(bm.s2), sub_group_reduce_max(bm.s3),
                                     sub_group_reduce_max(bm.s4), sub_group_reduce_max(bm.s5),
                                     sub_group_reduce_max(bm.s6), sub_group_reduce_max(bm.s7));
        const float8 mn = fmax(mrow, bmax), al = exp(mrow - mn);
        lrow = lrow * al + exp(s[0] - mn) + exp(s[1] - mn);
        mrow = mn;
        continue;
      }
      const short8 p0 = nano_pack_bf16(exp(s[0] - mrow) / denom);
      const short8 p1 = nano_pack_bf16(exp(s[1] - mrow) / denom);
      #define PV_RUN(u_idx, p_val) do { \
        if (whole[u_idx]) { \
          __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 8; j += 2) { \
            uint _v[16]; \
            sg_load_16b_vnni_x2(vb, ATT_D * 2u, height, pitch, d_base + 16u * j, g0[u_idx][0], _v); \
            if (j == 0) { o0 = dpas_bf16((p_val), as_int8(vload8(0, _v)), o0); o1 = dpas_bf16((p_val), as_int8(vload8(1, _v)), o1); } \
            if (j == 2) { o2 = dpas_bf16((p_val), as_int8(vload8(0, _v)), o2); o3 = dpas_bf16((p_val), as_int8(vload8(1, _v)), o3); } \
            if (j == 4) { o4 = dpas_bf16((p_val), as_int8(vload8(0, _v)), o4); o5 = dpas_bf16((p_val), as_int8(vload8(1, _v)), o5); } \
            if (j == 6) { o6 = dpas_bf16((p_val), as_int8(vload8(0, _v)), o6); o7 = dpas_bf16((p_val), as_int8(vload8(1, _v)), o7); } \
          } \
        } else if (runs[u_idx]) { \
          __attribute__((opencl_unroll_hint)) for (uint j2 = 0; j2 < 4; j2++) { \
            uint ba[8], bb[8]; \
            __attribute__((opencl_unroll_hint)) for (uint g = 0; g < 4; g++) { \
              ushort r8[8]; \
              intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)vb, ATT_D * 2, height, pitch, \
                                                        (int2)(d_base + 32u * j2, g0[u_idx][g]), r8); \
              ba[2 * g] = (uint)r8[0] | ((uint)r8[1] << 16); ba[2 * g + 1] = (uint)r8[2] | ((uint)r8[3] << 16); \
              bb[2 * g] = (uint)r8[4] | ((uint)r8[5] << 16); bb[2 * g + 1] = (uint)r8[6] | ((uint)r8[7] << 16); \
            } \
            if (j2 == 0) { o0 = dpas_bf16((p_val), as_int8(vload8(0, ba)), o0); o1 = dpas_bf16((p_val), as_int8(vload8(0, bb)), o1); } \
            if (j2 == 1) { o2 = dpas_bf16((p_val), as_int8(vload8(0, ba)), o2); o3 = dpas_bf16((p_val), as_int8(vload8(0, bb)), o3); } \
            if (j2 == 2) { o4 = dpas_bf16((p_val), as_int8(vload8(0, ba)), o4); o5 = dpas_bf16((p_val), as_int8(vload8(0, bb)), o5); } \
            if (j2 == 3) { o6 = dpas_bf16((p_val), as_int8(vload8(0, ba)), o6); o7 = dpas_bf16((p_val), as_int8(vload8(0, bb)), o7); } \
          } \
        } else { \
          __attribute__((opencl_unroll_hint)) for (uint qh = 0; qh < 2; qh++) { \
            ushort r[16][4]; \
            __attribute__((opencl_unroll_hint)) for (uint k = 0; k < 16; k++) { \
              uint ck = sub_group_broadcast(cell[u_idx], k); \
              ushort4 v = intel_sub_group_block_read_us4((__global const ushort *)(nano_kv(vh, host_v, resident, ck) + c * ATT_D) + d_base + 64u * qh); \
              r[k][0] = v.s0; r[k][1] = v.s1; r[k][2] = v.s2; r[k][3] = v.s3; \
            } \
            __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 4; j++) { \
              uint pr[8]; \
              __attribute__((opencl_unroll_hint)) for (uint q2 = 0; q2 < 8; q2++) \
                pr[q2] = (uint)r[2 * q2][j] | ((uint)r[2 * q2 + 1][j] << 16); \
              const uint idx = 4u * qh + j; \
              if (idx == 0) o0 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o0); \
              if (idx == 1) o1 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o1); \
              if (idx == 2) o2 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o2); \
              if (idx == 3) o3 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o3); \
              if (idx == 4) o4 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o4); \
              if (idx == 5) o5 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o5); \
              if (idx == 6) o6 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o6); \
              if (idx == 7) o7 = dpas_bf16((p_val), as_int8(vload8(0, pr)), o7); \
            } \
          } \
        } \
      } while (0)
      PV_RUN(0, p0);
      PV_RUN(1, p1);
      #undef PV_RUN
    }
  }
  #define ST_H(j, ov) do { \
    float fv[8]; vstore8((ov), 0, fv); const uint d = d_base + 16u * (j) + lane; \
    for (uint m = 0; m < 8; m++) { if (hk0 + m >= ATT_HEADS / ATT_KV) break; \
      o16[((r0 + t) * nq + c * (ATT_HEADS / ATT_KV) + hk0 + m) * ATT_D + d] = f32_to_bf16(fv[m]); } \
  } while (0)
  ST_H(0, o0); ST_H(1, o1); ST_H(2, o2); ST_H(3, o3); ST_H(4, o4); ST_H(5, o5); ST_H(6, o6); ST_H(7, o7);
  #undef ST_H
}
#else
REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void p_attn_fp32(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                          __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells_all,
                          __global const uint *ncells, __global const PromptPlan *pp, __global float *out,
                          uint npp,
                          __global const ushort *host_k, __global const ushort *host_v, uint resident) {
  __local ushort qs_all[16][16 * 128];  // 64 KiB per work-group
  const uint hg = hp / 8u, sg = get_sub_group_id(), rows = get_num_sub_groups() / hg;
  const uint t = rows * get_group_id(1) + sg / hg, h0 = 8u * (sg % hg), lane = sg_lane();
  if (t >= pp->n) return;
  const ulong r0 = pp->row0;
  const uint c = h0 / ATT_SLOTS, hk0 = h0 % ATT_SLOTS, n = ncells[r0 + t];
  if (n == 0u) return;
  __local ushort *qs = qs_all[sg];
  __global const ushort *q = qt + (r0 + t) * ATT_D * hp + h0;
  __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16u; k++)
    sg_write_local_us8(qs + 128u * k, as_ushort8(vload8(0, q + (ulong)(16u * k + lane) * hp)));
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  float8 o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;
  float8 o8 = 0, o9 = 0, o10 = 0, o11 = 0, o12 = 0, o13 = 0, o14 = 0, o15 = 0;
  float8 mrow = (float8)(-INFINITY), lrow = (float8)0.0f;
  __global const uint *cells = cells_all + (r0 + t) * ATT_CELLS;
  for (uint i0 = 0; i0 < n; i0 += 32u) {
    uint cell[2];
    bool valid[2];
    float8 s[2];
    __attribute__((opencl_unroll_hint)) for (uint u = 0; u < 2; u++) {
      valid[u] = i0 + 16u * u + lane < n;
      uint cid = cells[valid[u] ? i0 + 16u * u + lane : i0];
      cell[u] = kv_cell(kv_page(pt, npp, pp->slot, cid), cid);
      __global const uint *kr = (__global const uint *)(nano_kv(kh, host_k, resident, cell[u]) + c * ATT_D);
      float8 s0 = 0, s1 = 0;
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16u; k += 4) {
        int8 b0 = as_int8(vload8(0, kr + 8u * (k + 0))), b1 = as_int8(vload8(0, kr + 8u * (k + 1)));
        int8 b2 = as_int8(vload8(0, kr + 8u * (k + 2))), b3 = as_int8(vload8(0, kr + 8u * (k + 3)));
        s0 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 0))), b0, s0);
        s1 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 1))), b1, s1);
        s0 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 2))), b2, s0);
        s1 = dpas_bf16(as_short8(sg_read_local_us8(qs + 128u * (k + 3))), b3, s1);
      }
      s[u] = valid[u] ? (s0 + s1) * (1.f / 16.f) : (float8)(-INFINITY);
    }
    const float8 bm = fmax(s[0], s[1]);
    if (sub_group_any(any(bm > mrow + 8.0f))) {
      const float8 bmax = (float8)(sub_group_reduce_max(bm.s0), sub_group_reduce_max(bm.s1),
                                   sub_group_reduce_max(bm.s2), sub_group_reduce_max(bm.s3),
                                   sub_group_reduce_max(bm.s4), sub_group_reduce_max(bm.s5),
                                   sub_group_reduce_max(bm.s6), sub_group_reduce_max(bm.s7));
      const float8 mn = fmax(mrow, bmax), al = exp(mrow - mn);
      o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al;
      o8 *= al; o9 *= al; o10 *= al; o11 *= al; o12 *= al; o13 *= al; o14 *= al; o15 *= al;
      lrow *= al;
      mrow = mn;
    }
    const float8 ea = exp(s[0] - mrow), eb = exp(s[1] - mrow);
    lrow += ea + eb;
    for (uint u = 0; u < 2; u++) {
      const float8 pu = u ? eb : ea;
      for (uint k = 0; k < 16u; k++) {
        const uint ck = sub_group_broadcast(cell[u], k);
        const float8 p = intel_sub_group_shuffle(pu, k);
        __global const ushort *v = nano_kv(vh, host_v, resident, ck) + c * ATT_D + lane;
        o0 = fma(p, (float8)bf16_to_f32(v[  0]), o0); o1 = fma(p, (float8)bf16_to_f32(v[ 16]), o1);
        o2 = fma(p, (float8)bf16_to_f32(v[ 32]), o2); o3 = fma(p, (float8)bf16_to_f32(v[ 48]), o3);
        o4 = fma(p, (float8)bf16_to_f32(v[ 64]), o4); o5 = fma(p, (float8)bf16_to_f32(v[ 80]), o5);
        o6 = fma(p, (float8)bf16_to_f32(v[ 96]), o6); o7 = fma(p, (float8)bf16_to_f32(v[112]), o7);
        o8 = fma(p, (float8)bf16_to_f32(v[128]), o8); o9 = fma(p, (float8)bf16_to_f32(v[144]), o9);
        o10 = fma(p, (float8)bf16_to_f32(v[160]), o10); o11 = fma(p, (float8)bf16_to_f32(v[176]), o11);
        o12 = fma(p, (float8)bf16_to_f32(v[192]), o12); o13 = fma(p, (float8)bf16_to_f32(v[208]), o13);
        o14 = fma(p, (float8)bf16_to_f32(v[224]), o14); o15 = fma(p, (float8)bf16_to_f32(v[240]), o15);
      }
    }
  }
  for (uint x = 1; x < 16; x *= 2) lrow += intel_sub_group_shuffle_xor(lrow, x);
  const float8 inv_l = (float8)1.0f / fmax(lrow, (float8)1e-30f);
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l; o4 *= inv_l; o5 *= inv_l; o6 *= inv_l; o7 *= inv_l;
  o8 *= inv_l; o9 *= inv_l; o10 *= inv_l; o11 *= inv_l; o12 *= inv_l; o13 *= inv_l; o14 *= inv_l; o15 *= inv_l;
  #define ST_F(j, ov) do { \
    float fv[8]; vstore8((ov), 0, fv); const uint d = 16u * (j) + lane; \
    for (uint m = 0; m < 8; m++) { if (hk0 + m >= ATT_HEADS / ATT_KV) break; \
      out[((r0 + t) * nq + c * (ATT_HEADS / ATT_KV) + hk0 + m) * ATT_D + d] = fv[m]; } \
  } while (0)
  ST_F(0, o0); ST_F(1, o1); ST_F(2, o2); ST_F(3, o3); ST_F(4, o4); ST_F(5, o5); ST_F(6, o6); ST_F(7, o7);
  ST_F(8, o8); ST_F(9, o9); ST_F(10, o10); ST_F(11, o11); ST_F(12, o12); ST_F(13, o13); ST_F(14, o14); ST_F(15, o15);
  #undef ST_F
}
#endif
#endif
