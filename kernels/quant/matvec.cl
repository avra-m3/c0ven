// Matrix-vector products with quantised weights in the runs layout and a8 activations (decode.h): one weight type per
// module (-DQTYPE), LANES lanes of a 16-wide sub-group per row (-DLANES: 16, 8 or 4), WG_SG sub-groups a work-group,
// up to MAXT tokens sharing each weight read (-DMAXT: 8, or 16 for the decode steps of more than 8 rows). matvec: a
// dense slice, rows x K. matvec_ks: K split over a work-group's sub-groups, for slices of few rows. moe_gate_up_g:
// h[a] = silu(gate x) * up x for each assignment a (row, expert) of a group. moe_down_g: y[a] = down h[a] for each,
// with its own activation.
#include "decode.h"
#include "moe_tile.h"
#include "swiglu.h"

#ifndef LANES
#define LANES 16
#endif
#define WG_SG 4
#define RPS (SG_SIZE / LANES)          // rows per sub-group
#ifndef MAXT
#define MAXT 8
#endif

static inline float lanes_sum(float x) {
#if LANES == 16
  return sg_sum(x);
#else
  for (uint m = 1; m < LANES; m <<= 1) x += sg_xor(x, m);
  return x;
#endif
}

// A nonzero width fixes the token loop at list recording time. The last activation fills unused places;
// the caller writes only ntok results. Width zero skips unused places inside the loop.
static inline void row_dot(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act, uint K,
                           uint act_stride, uint ntok, uint width, uint u0, uint du, float acc[MAXT] GRID_PARAM) {
  const uint limit = width ? width : MAXT;
  for (uint t = 0; t < limit; t++) acc[t] = 0.0f;
  for (uint u = u0; u < K / 32; u += du) {
    uint w[8];
    float lo, hi, mn, mh;
    ulong k = (ulong)r * bpr + u / UNITS_PER_BLOCK;
#if QTYPE == QT_Q8_0
    vstore8(vload8(k, (__global const uint *)W), 0, w);
    lo = hi = vload_half(k, (__global const half *)(W + n * 32));
    mn = mh = 0;
#elif QTYPE == QT_IQ4_NL
    uint4 codes = vload4(k, (__global const uint *)W);
    for (uint i = 0; i < 4; i++) iq4_word(codes[i], &w[i], &w[4 + i], grid);
    lo = hi = ld_half(FIELD(1, k));
    mn = mh = 0;
#else
    decode_unit(W, n, k, u % UNITS_PER_BLOCK, w, &lo, &hi, &mn, &mh GRID_ARG);
#endif
    for (uint t = 0; t < limit; t++) {
      if (width || t < ntok) {
        __global const uchar *a = act + (width ? min(t, ntok - 1) : t) * act_stride;
        uint q[8];
        vstore8(vload8(u, (__global const uint *)a), 0, q);
        float da = ((__global const float *)(a + K))[u];
        acc[t] += da * unit_dot(w, q, lo, hi, mn, mh);
      }
    }
  }
  for (uint t = 0; t < limit; t++) acc[t] = lanes_sum(acc[t]);
}

static inline void matvec_rows(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                               uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                               __global const uint *ids, uint first, uint count, uint width GRID_PARAM) {
  const uint ntok = *ntok_p;
  if (!ntok) return;
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < count;
  if (!valid) r = count - 1;  // lanes stay in the sub-group's reductions
  uint source = ids ? ids[r] - first : r;
  float acc[MAXT];
#if QTYPE == QT_Q4_K || QTYPE == QT_Q5_K || QTYPE == QT_IQ4_NL
  // The six- and eight-token lists also serve five and seven. Keep both loop bounds constant for the compiler.
  if (width >= 6 && ntok < width)
    row_dot(W, (ulong)rows * bpr, source, bpr, act, K, act_stride, ntok, width - 1, sg_lane() % LANES, LANES,
            acc GRID_ARG);
  else
#endif
    row_dot(W, (ulong)rows * bpr, source, bpr, act, K, act_stride, ntok, width, sg_lane() % LANES, LANES, acc GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < ntok; t++) y[t * y_stride + r] = acc[t];
}

REQD_SG __kernel void matvec(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                             uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                             __global const uchar *grids) {
  LOAD_GRID(grids)
  matvec_rows(W, rows, bpr, act, K, act_stride, ntok_p, y, y_stride, 0, 0, rows, 0 GRID_ARG);
}

#if QTYPE == QT_Q8_0 && LANES == 16
// Four whole output rows per group, 2,048 columns. Keep row_dot's two half sums and lane order at every width.
static inline void q8_2048(__global const uchar *W, uint rows, __global const uchar *act, uint ntok,
                           __global float *y, uint width) {
  const uint r = get_group_id(0) * WG_SG + sg_id();
  float acc[MAXT] = {0};
  for (uint u = sg_lane(); u < 64; u += LANES) {
    uint w[8];
    vstore8(vload8(r * 64 + u, (__global const uint *)W), 0, w);
    float dw = vload_half(r * 64 + u, (__global const half *)(W + rows * 2048));
    for (uint t = 0; t < width; t++) {
      // Lists can be wider than the step. Repeat its last activation and discard those outputs.
      __global const uchar *a = act + min(t, ntok - 1) * A8_BYTES(2048);
      uint q[8];
      vstore8(vload8(u, (__global const uint *)a), 0, q);
      float da = ((__global const float *)(a + 2048))[u];
      acc[t] += da * unit_dot(w, q, dw, dw, 0, 0);
    }
  }
  for (uint t = 0; t < width; t++) {
    float sum = sg_sum(acc[t]);
    if (sg_lane() == 0 && t < ntok) y[t * rows + r] = sum;
  }
}
#endif

#if (MAXT == 8 || QTYPE == QT_Q8_0) && MATVEC_STEP_MODULE(QTYPE, LANES)
#if QTYPE == QT_Q8_0
#if MAXT == 8
#define MV_STEP(N)                                                                                           \
  REQD_SG __kernel void matvec_step_##N(__global const uchar *W, uint rows, __global const uchar *act,        \
                                       __global const uint *ntok, __global float *y) {                        \
    if (*ntok) q8_2048(W, rows, act, *ntok, y, N);                                                            \
  }
#else
// The second group in y takes the last four or eight tokens of a wide list.
#define MV_STEP(N)                                                                                           \
  REQD_SG __kernel void matvec_step_##N(__global const uchar *W, uint rows, __global const uchar *act,        \
                                       __global const uint *ntok, __global float *y) {                        \
    const uint t = 8 * get_group_id(1);                                                                     \
    const uint width = N == 12 && t ? 4 : 8;                                                                \
    if (*ntok > t) q8_2048(W, rows, act + t * A8_BYTES(2048), *ntok - t, y + t * rows, width);              \
  }
#endif
#else
#define MV_STEP(N)                                                                                              \
  REQD_SG __kernel void matvec_step_##N(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, \
                                      uint K, uint act_stride, __global const uint *ntok_p, __global float *y,   \
                                      uint y_stride, __global const uchar *grids) {                             \
    LOAD_GRID(grids)                                                                                             \
    matvec_rows(W, rows, bpr, act, K, act_stride, ntok_p, y, y_stride, 0, 0, rows, N GRID_ARG);                   \
  }
#endif
#if MAXT == 8
MV_STEP(1)
MV_STEP(2)
MV_STEP(3)
MV_STEP(4)
MV_STEP(6)
MV_STEP(8)
#else
MV_STEP(12)
MV_STEP(16)
#endif
#undef MV_STEP
#endif

// Read only the count rows whose IDs are in [first, first + rows). The runs strides still span the full shard.
REQD_SG __kernel void matvec_indexed(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                                     uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                                     __global const uchar *grids, __global const uint *ids, uint first, uint count) {
  LOAD_GRID(grids)
  matvec_rows(W, rows, bpr, act, K, act_stride, ntok_p, y, y_stride, ids, first, count, 0 GRID_ARG);
}

// matvec with K split over the work-group's ks sub-groups (ks <= 8): a slice of few rows has too few sub-groups
// otherwise to keep the card busy. A work-group takes RPS rows; its sub-group s takes units lane + LANES (s + ks i) of
// each. The sub-groups' sums meet in local memory and sub-group 0 adds them in order of s. Groups ceil(rows / RPS),
// 16 ks.
REQD_SG __kernel void matvec_ks(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                                uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                                __global const uchar *grids, uint ks) {
  __local float part[MAXT][8][SG_SIZE];
  LOAD_GRID(grids)
  const uint s = sg_id(), ntok = *ntok_p;
  uint r = get_group_id(0) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  float acc[MAXT];
  row_dot(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, 0, sg_lane() % LANES + LANES * s, LANES * ks,
          acc GRID_ARG);
  for (uint t = 0; t < ntok; t++) part[t][s][sg_lane()] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s != 0) return;
  for (uint t = 0; t < ntok; t++) {
    float v = 0.0f;
    for (uint j = 0; j < ks; j++) v += part[t][j][sg_lane()];
    if (valid && sg_lane() % LANES == 0) y[t * y_stride + r] = v;
  }
}

static inline float silu(float x) { return x / (1.0f + exp(-x)); }

// An expert's products by groups (MoeGroup): group g (group id 1) is one cached expert and up to MOE_GROUP_MAX
// assignments, so each weight row is decoded once for all of them. The expert's gate slice starts at its slot, its
// up slice up_off bytes and its down slice down_off bytes into it, each rows x K. Assignment a's activation is a8 at
// act + (a / per_tok) * act_stride (gate and up) or act + a * act_stride (down); outputs go to h[a] and y[a].
// Groups past *ngroups return.
static inline void row_dot_g(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act, uint K,
                             uint act_stride, uint div, const uint asg[MOE_GROUP_MAX], uint na,
                             float acc[MOE_GROUP_MAX] GRID_PARAM) {
#if MAXT == 8 && (LANES == 16 || LANES == 4) && (QTYPE == QT_Q4_K || QTYPE == QT_Q5_K || QTYPE == QT_Q6_K)
  // The whole group shares na. A single assignment needs only one accumulator and one lane reduction.
  if (na == 1) {
    float one[MAXT];
    row_dot(W, n, r, bpr, act + (asg[0] / div) * act_stride, K, act_stride, 1, 1, sg_lane() % LANES, LANES,
            one GRID_ARG);
    acc[0] = one[0];
    return;
  }
#endif
  uint lane = sg_lane() % LANES;
  uint units = K / 32;
  for (uint t = 0; t < MOE_GROUP_MAX; t++) acc[t] = 0.0f;
  for (uint u = lane; u < units; u += LANES) {
    uint w[8];
    float lo, hi, mn, mh;
    ulong k = (ulong)r * bpr + u / UNITS_PER_BLOCK;
    decode_unit(W, n, k, u % UNITS_PER_BLOCK, w, &lo, &hi, &mn, &mh GRID_ARG);
    for (uint t = 0; t < MOE_GROUP_MAX; t++) {
      if (t < na) {
        uint q[8];
        float da = load_act(act + (asg[t] / div) * act_stride, K, u, q);
        acc[t] += da * unit_dot(w, q, lo, hi, mn, mh);
      }
    }
  }
  for (uint t = 0; t < MOE_GROUP_MAX; t++) acc[t] = lanes_sum(acc[t]);
}

REQD_SG __kernel void moe_gate_up_g(__global const uchar *cache, ulong slot_bytes, __global const MoeGroup *groups,
                                    __global const uint *ngroups, uint rows, uint bpr, ulong up_off,
                                    __global const uchar *act, uint K, uint act_stride, uint per_tok,
                                    __global float *h, __global const uchar *grids) {
  if (get_group_id(1) >= *ngroups) return;  // before the grid's barrier: the whole work-group leaves
  LOAD_GRID(grids)
  MoeGroup g = groups[get_group_id(1)];
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  __global const uchar *G = cache + (ulong)g.slot * slot_bytes;
  ulong n = (ulong)rows * bpr;
  float gv[MOE_GROUP_MAX], uv[MOE_GROUP_MAX];
  row_dot_g(G, n, r, bpr, act, K, act_stride, per_tok, g.asg, g.n, gv GRID_ARG);
  row_dot_g(G + up_off, n, r, bpr, act, K, act_stride, per_tok, g.asg, g.n, uv GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < MOE_GROUP_MAX; t++)
      if (t < g.n) h[g.asg[t] * rows + r] = SWIGLU(gv[t], uv[t]);
}

REQD_SG __kernel void moe_down_g(__global const uchar *cache, ulong slot_bytes, __global const MoeGroup *groups,
                                 __global const uint *ngroups, uint rows, uint bpr, ulong down_off,
                                 __global const uchar *act, uint K, uint act_stride, __global float *y,
                                 __global const uchar *grids) {
  if (get_group_id(1) >= *ngroups) return;  // before the grid's barrier: the whole work-group leaves
  LOAD_GRID(grids)
  MoeGroup g = groups[get_group_id(1)];
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  __global const uchar *D = cache + (ulong)g.slot * slot_bytes + down_off;
  float acc[MOE_GROUP_MAX];
  row_dot_g(D, (ulong)rows * bpr, r, bpr, act, K, act_stride, 1, g.asg, g.n, acc GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < MOE_GROUP_MAX; t++)
      if (t < g.n) y[g.asg[t] * rows + r] = acc[t];
}
