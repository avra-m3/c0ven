// Decode steps for Qwen4-35B-A3B.
#include "a8.h"
#include "sync.h"
#include "builtins.h"
#include "layout.h"
#include "moe_tile.h"
#include "ring_commit.h"
#include "step.h"
#include "topk.h"
#include "xmx.h"

#define RT_USED Q_USED
#define RT_SG SG_SIZE
#include "qwen-family/decode_router.h"

#define MG_USED Q_USED
#include "moe_group.h"

// Row arithmetic and positions for decode steps.
#define ATT_D Q_ATT_D
#define ATT_HEADS Q_ATT_H
#define ATT_KV Q_ATT_KV
#define ATT_CELLS Q_IDX_CELLS
#define ATT_SCALE Q_ATT_SCALE
#define ATT_SPLIT Q_ATT_SPLIT
#include "attention_decode.h"
#define HC_STREAMS Q_HC
#define HC_MEAN Q_HC_MEAN
#include "hc.h"
#define GDN_K Q_GDN_D
#include "gdn.h"
#define INDEX_HEADS Q_IDX_H
#define INDEX_DIM Q_IDX_D
#include "indexer.h"
#include "math.h"

// Hyper-connections (section 1)

#define ROW_OR_RETURN(r) \
  if ((r) >= plan->nrows) return;

// The residual starts as four copies of the token's embedding. Groups (Q_HC_DIM / 64, width), 64.
__kernel void hc_init(__global const float *x, __global const StepPlan *plan, __global float *R) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  R[(ulong)r * Q_HC_DIM + i] = x[hc_source(r, Q_EMBD, i)];
}

// The four streams' RMS norms: out[r][s] = in[r][s] / rms * gamma[s], and as bf16 into outb when it is not null
// (for mv_xmx_bf16). Groups (Q_HC, width), 256.
__kernel void rms_norm(__global const float *in, __global const float *gamma, __global const StepPlan *plan,
                       __global float *out, __global ushort *outb) {
  __local float red[64];
  uint g = get_group_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  ulong base = (ulong)r * Q_HC_DIM + (ulong)g * Q_EMBD;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) ss += in[base + i] * in[base + i];
  float rs = hc_rms(ss, Q_EMBD, Q_EPS, red);
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) {
    float v = in[base + i] * rs * gamma[g * Q_EMBD + i];
    out[base + i] = v;
    if (outb) outb[base + i] = f32_to_bf16(v);
  }
}

// The mix's output (1.1, step 3): x[i] = 1/4 sum_s n_s[i] * sigma(a_s[i]), with a value-major: a_s[i] = a[4 i + s]
// (the core reorders the up projection's rows so). Groups (Q_EMBD / 64, width), 64.
__kernel void hc_mix(__global const float *n, __global const float *a, __global const StepPlan *plan,
                     __global float *x) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  x[(ulong)r * Q_EMBD + i] = hc_read(r, Q_EMBD, Q_HC_DIM, i, n, a);
}

// The up projection and hc_mix in one, on the XMX units: dpas up projection of lrb (bf16 rows of Q_HC_LR, in tiles of
// 8 rows up to the tile that holds the plan's last row, whose rows past it come as zeros as in mv_xmx_bf16;
// to_bf16_rows), 16 or 8 of W's value-major rows a sub-group (4 values' a for the 4 streams), then hc_mix's sum in
// stream order. A work-group's sub-groups write 32 values of x, also as bf16 into xb (rows Q_EMBD apart) and as a8
// into xa (rows Q_EMBD + Q_EMBD / 8 bytes apart). Groups (Q_HC_DIM / 128), 128.
#define UPM_SGS (128 / XMX_LANES)
#include "qwen-family/hc_decode.h"

REQD_XMX_SG __kernel void hc_up_mix_xmx(__global const ushort *W, __global const ushort *lrb, __global const float *n,
                                        __global const StepPlan *plan, __global float *x, __global uchar *xa,
                                        __global ushort *xb) {
  __local float xs[STEP_ROWS][32];
  hc_up_mix_xmx_impl(W, lrb, n, plan, x, xa, xb, xs);
}

#ifdef ENGINE_HPG
#include "qwen-family/hc_up_mix_hpg.h"

// Same 7-argument contract as hc_up_mix_xmx. Groups (Q_HC_DIM / 128), 256 (16 sub-groups of 16 lanes).
REQD_SG __kernel void hc_up_mix_hpg(__global const ushort *W, __global const ushort *lrb, __global const float *n,
                                    __global const StepPlan *plan, __global float *x, __global uchar *xa,
                                    __global ushort *xb) {
  __local uint lru[HC_UP_HPG_TILE][Q_HC_LR / 2];
  __local float ns[HC_UP_HPG_TILE][Q_HC][32];
  __local float xs[HC_UP_HPG_TILE][32];
  hc_up_mix_hpg_impl(W, lrb, n, plan, x, xa, xb, lru, ns, xs);
}
#endif

// After an exchange (1.2): y = the cards' partial sums added in card order, R_s += 2 sigma(inject_s / 4) y. P holds
// ncards blocks of [width][Q_EMBD]; inject rows are inj_stride apart. Groups (Q_EMBD / 64, width), 64.
__kernel void hc_combine(__global const float *P, uint ncards, uint width, __global const float *inject,
                         uint inj_stride, __global const StepPlan *plan, __global float *R) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  float y = 0.0f;
  for (uint c = 0; c < ncards; c++) y += P[((ulong)c * width + r) * Q_EMBD + i];
  for (uint s = 0; s < Q_HC; s++)
    R[(ulong)r * Q_HC_DIM + s * Q_EMBD + i] += hc_gain(inject[r * inj_stride + s]) * y;
}

// hc_combine, then rms_norm of the block that follows (gamma) into out and outb, in one pass: the same sums in the
// same order as the two kernels. Up to two cards. Groups (Q_HC, width), 256.
__kernel void hc_combine_norm(__global const float *P, uint ncards, uint width, __global const float *inject,
                              uint inj_stride, __global const float *gamma, __global const StepPlan *plan,
                              __global float *R, __global float *out, __global ushort *outb) {
  __local float red[64];
  hc_combine_norm_impl(P, ncards, width, inject, inj_stride, gamma, plan, R, out, outb, red);
}
// Gated DeltaNet (section 2). This card's share: nkh key heads and nvh value heads, local value head lv
// reading local key head lv % nkh. Channels of m and u: [q: nkh x 128 | k: nkh x 128 | v: nvh x 128], rows nch apart.

// The causal convolution and SiLU (2.3), row after row, then the L2 norm of the q and k heads (2.4). The ring keeps
// the last three m by position. In a window (plan->window) it is not written: rows take earlier rows' m of their own
// run from m, wm keeps the window's m (rows nch apart), and gdn_conv_commit writes the accepted rows'. Groups
// (nch / 128), 128, one a head of channels; the first nqk (q, k) are normed in sub-groups of 32 as p_gdn_l2norm is,
// for the same sums.
#include "qwen-family/convolution.h"

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv(__global const float *m, __global const float *w, __global float *state, ulong slot_stride,
                       uint nch, uint nqk, __global const StepPlan *plan, __global float *u, __global float *wm) {
  __local float red[64];
  gdn_conv_step(m, w, state, slot_stride, nch, nqk, plan, u, wm, red);
}

// The commit of a window's convolution rings: each run's accepted rows' m into its slot's ring. Groups
// ceil(nch / 64), 64.
__kernel void gdn_conv_commit(__global const float *wm, __global float *state, ulong slot_stride, uint nch,
                              __global const CommitPlan *cp) {
  uint ch = get_global_id(0);
  if (ch < nch) ring_commit_channel(wm, nch, state, slot_stride, nch, 0, ch, Q_GDN_HIST, cp);
}

// The recurrence (2.5) and the gated output norm (2.6), row after row: one work-group of 512 per local value head,
// 4 lanes per value column, the state in registers across rows. z and o rows are nvh x 128. In a window
// (plan->window) the slots' state is not written; gdn_commit replays the accepted rows on each slot from u and gb,
// which the window leaves in place. Groups (nvh, width), 512.
REQD_SG __kernel void gdn_recur(__global const float *u, uint nch, __global const float *ab, __global const float *A,
                                __global const float *dt, __global float *gb, __global const float *z,
                                __global float *S, ulong slot_stride, __global const float *norm, uint nkh, uint nvh,
                                __global const StepPlan *plan, __global float *o, __global uchar *oa) {
  __local float q[Q_GDN_D], k[Q_GDN_D], red[64], os[Q_GDN_D];
  const uint lv = get_group_id(0), lid = get_local_id(0), j = lid / GDN_PARTS, p = lid % GDN_PARTS;
  const uint kh = lv % nkh;
  const bool window = plan->window != 0;
  const ulong col = ((ulong)lv * Q_GDN_D + j) * Q_GDN_D;
  // Rows of distinct slots are independent. Outside a window, work-group (lv, r) takes row r if every row is another
  // slot's, else (lv, 0) takes all. A window has one run of rows a slot: (lv, g) takes the g-th run, and with one run,
  // the common case, (lv, 0) takes it without looking for runs.
  const uint nr = plan->nrows, g = get_group_id(1);
  uint r0 = 0, r1 = nr;
  if (!window) {
    if (plan->apart) r0 = g, r1 = min(g + 1, nr);
    else if (g > 0) return;
  } else if (plan->rows[nr - 1].slot != plan->rows[0].slot) {
    uint k = 0;
    for (r0 = 0; r0 < nr && k < g; r0++) k += r0 + 1 < nr && plan->rows[r0 + 1].slot != plan->rows[r0].slot;
    if (r0 >= nr) return;
    for (r1 = r0 + 1; r1 < nr && plan->rows[r1].slot == plan->rows[r0].slot;) r1++;
  } else if (g > 0) {
    return;
  }
  float st[GDN_PER];
  for (uint r = r0; r < r1; r++) {
    __global float *sr = S + plan->rows[r].slot * slot_stride + col;
    if (r == r0 || !window || plan->rows[r].slot != plan->rows[r - 1].slot) gdn_load(sr, p, st);
    __global const float *ur = u + (ulong)r * nch;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < Q_GDN_D) {
      q[lid] = ur[kh * Q_GDN_D + lid];
      k[lid] = ur[(nkh + kh) * Q_GDN_D + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float v = ur[(2 * nkh + lv) * Q_GDN_D + j];
    // The gates (2.2): ab rows hold alpha[nvh] then beta_raw[nvh]; gb rows keep g[nvh] then beta[nvh] for the commit.
    __global const float *a = ab + (ulong)r * 2 * nvh;
    const float g = A[lv] * softplus(a[lv] + dt[lv]), beta = sigmoid(a[nvh + lv]);
    float out = gdn_step(st, p, k, q, v, exp(g), beta);
    if (lid == 0) {
      gb[(ulong)r * 2 * nvh + lv] = g;
      gb[(ulong)r * 2 * nvh + nvh + lv] = beta;
    }
    if (!window) gdn_store(sr, p, st);
    out *= rsqrt((float)Q_GDN_D);
    float ss = wg_sum(p == 0 ? out * out : 0.0f, red);
    out = out * rsqrt(ss / (float)Q_GDN_D + Q_EPS) * norm[j] * sigmoid(z[((ulong)r * nvh + lv) * Q_GDN_D + j]);
    if (p == 0) {
      o[((ulong)r * nvh + lv) * Q_GDN_D + j] = out;
      os[j] = out;
    }
    // The head's 128 values into oa as a8 (a8.h): sub-group i < 4 takes values 32 i .. 32 i + 31.
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint K = nvh * Q_GDN_D, i = sg_id();
    if (i < Q_GDN_D / 32) a8_store(vload2(sg_lane(), os + 32 * i), oa + (ulong)r * (K + K / 8), K, lv * 4 + i);
  }
}

// Each group owns one tile of value columns for wide distinct-slot steps. o holds unnormalized values for gdn_output.
REQD_SG __kernel void gdn_recur_tiled(__global const float *u, uint nch, __global const float *ab,
                                      __global const float *A, __global const float *dt, __global float *gb,
                                      __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                      __global const StepPlan *plan, __global float *o) {
  __local float q[Q_GDN_D], k[Q_GDN_D];
  const uint lv = get_group_id(0), tile = get_group_id(2), lid = get_local_id(0), p = lid % GDN_PARTS;
  const uint j = tile * (Q_GDN_D / GDN_TILES) + lid / GDN_PARTS;
  const uint kh = lv % nkh;
  const bool window = plan->window != 0;
  const ulong col = ((ulong)lv * Q_GDN_D + j) * Q_GDN_D;
  // Rows of distinct slots are independent. Outside a window, work-group (lv, r) takes row r if every row is another
  // slot's, else (lv, 0) takes all. A window has one run of rows a slot: (lv, g) takes the g-th run, and with one run,
  // the common case, (lv, 0) takes it without looking for runs.
  const uint nr = plan->nrows, g = get_group_id(1);
  uint r0 = 0, r1 = nr;
  if (!window) {
    if (plan->apart) r0 = g, r1 = min(g + 1, nr);
    else if (g > 0) return;
  } else if (plan->rows[nr - 1].slot != plan->rows[0].slot) {
    uint k = 0;
    for (r0 = 0; r0 < nr && k < g; r0++) k += r0 + 1 < nr && plan->rows[r0 + 1].slot != plan->rows[r0].slot;
    if (r0 >= nr) return;
    for (r1 = r0 + 1; r1 < nr && plan->rows[r1].slot == plan->rows[r0].slot;) r1++;
  } else if (g > 0) {
    return;
  }
  float st[GDN_PER];
  for (uint r = r0; r < r1; r++) {
    __global float *sr = S + plan->rows[r].slot * slot_stride + col;
    if (r == r0 || !window || plan->rows[r].slot != plan->rows[r - 1].slot) gdn_load(sr, p, st);
    __global const float *ur = u + (ulong)r * nch;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < Q_GDN_D) {
      q[lid] = ur[kh * Q_GDN_D + lid];
      k[lid] = ur[(nkh + kh) * Q_GDN_D + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float v = ur[(2 * nkh + lv) * Q_GDN_D + j];
    // The gates (2.2): ab rows hold alpha[nvh] then beta_raw[nvh]; gb rows keep g[nvh] then beta[nvh] for the commit.
    __global const float *a = ab + (ulong)r * 2 * nvh;
    const float g = A[lv] * softplus(a[lv] + dt[lv]), beta = sigmoid(a[nvh + lv]);
    if (tile == 0 && lid == 0) {
      gb[(ulong)r * 2 * nvh + lv] = g;
      gb[(ulong)r * 2 * nvh + nvh + lv] = beta;
    }
    float out = gdn_step(st, p, k, q, v, exp(g), beta);
    if (!window) gdn_store(sr, p, st);
    if (p == 0) o[((ulong)r * nvh + lv) * Q_GDN_D + j] = out * rsqrt((float)Q_GDN_D);
  }
}

// Normalize across the full head. Keep each square in lane zero of its column's quartet so the sum has
// the same order as the recurrence. One group per (head, row) packs the gated values for the projection.
REQD_SG __kernel void gdn_output(__global const float *o, __global const float *norm, __global const float *z,
                                 uint nvh, __global const StepPlan *plan, __global uchar *oa) {
  __local float red[64], os[Q_GDN_D];
  const uint lv = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  ROW_OR_RETURN(r)
  const uint j = lid / GDN_PARTS, p = lid % GDN_PARTS, K = nvh * Q_GDN_D;
  const ulong i = ((ulong)r * nvh + lv) * Q_GDN_D + j;
  float x = p == 0 ? o[i] : 0.0f;
  float ss = wg_sum(x * x, red);
  if (p == 0) os[j] = x * rsqrt(ss / (float)Q_GDN_D + Q_EPS) * norm[j] * sigmoid(z[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  uint sg = sg_id();
  if (sg < Q_GDN_D / 32)
    a8_store(vload2(sg_lane(), os + 32 * sg), oa + (ulong)r * (K + K / 8), K, lv * (Q_GDN_D / 32) + sg);
}

// The commit of a window's DeltaNet state: each run's accepted rows replayed on its slot's state from the window's u
// (rows nch apart) and gb. Each group owns the same columns as gdn_recur.
REQD_SG __kernel void gdn_commit(__global const float *u, uint nch, __global const float *gb, __global float *S,
                                 ulong slot_stride, uint nkh, uint nvh, __global const CommitPlan *cp) {
  __local float q[Q_GDN_D], k[Q_GDN_D];
  const uint lv = get_group_id(0), tile = get_group_id(2), lid = get_local_id(0), p = lid % GDN_PARTS;
  const uint j = tile * (Q_GDN_D / GDN_TILES) + lid / GDN_PARTS;
  const uint kh = lv % nkh;
  for (uint run = 0; run < cp->nruns; run++) {
    __global const CommitRun *cr = cp->runs + run;
    __global float *s = S + cr->slot * slot_stride + ((ulong)lv * Q_GDN_D + j) * Q_GDN_D;
    float st[GDN_PER];
    gdn_load(s, p, st);
    for (uint r = cr->row0; r < cr->row0 + cr->n; r++) {
      __global const float *ur = u + (ulong)r * nch;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < Q_GDN_D) {
        q[lid] = ur[kh * Q_GDN_D + lid];
        k[lid] = ur[(nkh + kh) * Q_GDN_D + lid];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      float v = ur[(2 * nkh + lv) * Q_GDN_D + j];
      float decay = exp(gb[(ulong)r * 2 * nvh + lv]), beta = gb[(ulong)r * 2 * nvh + nvh + lv];
      (void)gdn_step(st, p, k, q, v, decay, beta);
    }
    gdn_store(s, p, st);
  }
}
// Sparse attention (section 3). Local query head lh reads KV head lh / (nq / nkv).

#include "qwen-family/decode_keys.h"

// Q rows hold nq heads of 512: query (256) then gate (256). K and V rows hold nkv heads of 256. Work-groups
// [0, nq) norm and rotate the queries in place; [nq, nq + nkv) norm and rotate the keys and store keys and values in
// the 8-bit cache at the row's position (3.2, 3.3, 3.7), in the page the table pt gives it (layout.h).
// Groups (nq + nkv, width), 256.
__kernel void attn_prep(__global float *Q, __global const float *K, __global const float *V, __global const float *qn,
                        __global const float *kn, uint nq, uint nkv, __global uchar *kc, __global uchar *vc,
                        __global const uint *pt, uint npp, __global const StepPlan *plan,
                        __global const SlotRope *sr, __global uchar *kh, __global uchar *vh,
                        __global const uint *where, float fs, uint yl, uint yh) {
  __local float x[Q_ATT_D], y[Q_ATT_D], red[64];
  attn_prep_impl(Q, K, V, qn, kn, nq, nkv, kc, vc, pt, npp, plan, sr, kh, vh, where, fs, yl, yh, false, x, y, red);
}

// Staged KV streaming variant of attn_prep: writes the step's Q8_0 K and V rows into compact pinned staging buffers kh, vh.
__kernel void attn_prep_staged(__global float *Q, __global const float *K, __global const float *V,
                               __global const float *qn, __global const float *kn, uint nq, uint nkv,
                               __global uchar *kc, __global uchar *vc, __global const uint *pt, uint npp,
                               __global const StepPlan *plan, __global const SlotRope *sr, __global uchar *kh,
                               __global uchar *vh, __global const uint *where, float fs, uint yl, uint yh) {
  __local float x[Q_ATT_D], y[Q_ATT_D], red[64];
  attn_prep_impl(Q, K, V, qn, kn, nq, nkv, kc, vc, pt, npp, plan, sr, kh, vh, where, fs, yl, yh, true, x, y, red);
}

// The indexer's keys are split by position between the cards (docs/DESIGN.md, section 4): block b belongs to card
// b % C, and its page p (p % C == b % C) holds its pooled key and the raw keys of its 4 positions at local page p / C
// (layout.h). Each card scores its own blocks and sends its best (idx_cand); both cards merge the two lists to the
// same selection (idx_merge).

// The indexer's query and raw key (3.4): iq rows hold 4 query heads then the key (640). Work-groups 0-3 norm and
// rotate a query head in place; work-group 4 stores the raw key (8-bit) when the row's block is this card's.
// Groups (5, width), 128.
__kernel void idx_prep(__global float *iq, __global const float *qn, __global uchar *raw, __global const uint *pt,
                       uint npp, __global const StepPlan *plan, __global const SlotRope *sr, uint c, uint C, float fs, uint yl,
                       uint yh) {
  __local float x[Q_IDX_D], red[64];
  decode_index_key(iq, qn, raw, pt, npp, plan, sr, c, C, fs, yl, yh, x, red);
}

// Pools the block a row completes (its position is a block's last), on the block's card: the mean of its 4 raw keys,
// normed, rotated by the positions of the block's first cell (sr). After idx_prep, so a window's raw keys are all
// stored. Groups (width), 128.
__kernel void idx_pool(__global const uchar *raw, __global const uint *pt, uint npp, __global const float *kn,
                       __global float *pooled, __global const StepPlan *plan, __global const SlotRope *sr, uint c,
                       uint C, float fs, uint yl, uint yh) {
  __local float blk[Q_IDX_D], red[64];
  decode_index_pool(raw, pt, npp, kn, pooled, plan, sr, c, C, fs, yl, yh, blk, red);
}

// score[lb] = sum_h relu(iq_h . K_b) for this card's blocks complete at the row's position (3.4, step 4), by local
// index lb (block lb C + c); rows nb_max apart. Groups (ceil(nb_max / 64), width), 64.
__kernel void idx_score(__global const float *iq, __global const float *pooled, __global const uint *pt, uint npp,
                        uint nb_max, __global const StepPlan *plan, __global float *scores, uint c, uint C) {
  uint lb = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  uint nkv = plan->rows[r].pos + 1;
  if (nkv <= Q_IDX_CELLS || lb >= idx_own(nkv / Q_IDX_BLOCK, c, C)) return;
  const uint page = kv_page(pt, npp, plan->rows[r].slot, (lb * C + c) * Q_IDX_BLOCK);
  __global const float *K = pooled + (ulong)(page / C) * Q_IDX_D;
  __global const float *q = iq + (ulong)r * (Q_IDX_H + 1) * Q_IDX_D;
  scores[(ulong)r * nb_max + lb] = index_score(q, K);
}

// A row's candidates on this card: its best Q_IDX_BLOCKS blocks, in block order, as (block, score) pairs, after
// their count: cand rows Q_IDX_CAND words apart. Rows within the width take every cell and send none. Groups (width),
// TOPK_WG.
REQD_SG __kernel void idx_cand(__global const float *scores, uint nb_max, __global const StepPlan *plan,
                               __global uint *blocks_all, __global float *bscores_all, __global uint *cand_all, uint c,
                               uint C) {
  __local uint hist[TOPK_HIST];
  __local uint scan[TOPK_WG];
  uint r = get_group_id(0), lid = get_local_id(0);
  ROW_OR_RETURN(r)
  uint nkv = plan->rows[r].pos + 1;
  __global uint *cand = cand_all + (ulong)r * Q_IDX_CAND;
  if (nkv <= Q_IDX_CELLS) {
    if (lid == 0) cand[0] = 0;
    return;
  }
  uint own = idx_own(nkv / Q_IDX_BLOCK, c, C);
  __global uint *blocks = blocks_all + (ulong)r * Q_IDX_BLOCKS;
  __global float *bscores = bscores_all + (ulong)r * Q_IDX_BLOCKS;
  uint got = topk_select(scores + (ulong)r * nb_max, own, Q_IDX_BLOCKS, blocks, bscores, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint i = lid; i < got; i += TOPK_WG) vstore2((uint2)(blocks[i] * C + c, as_uint(bscores[i])), 1 + i, cand);
  if (lid == 0) cand[0] = got;
}

// Merge the cards' candidates in block order so lower block IDs win ties across cards.
// Emit the selected whole blocks in order, followed by every cell of the unfinished block.
REQD_SG __kernel void idx_merge(__global const uint *cand_all, uint C, uint width, __global const StepPlan *plan,
                                __global float *merged_all, __global uint *blocks_all,
                                __global uint *cells_all, __global uint *ncells) {
  __local uint hist[TOPK_HIST];
  __local uint scan[TOPK_WG];
  __local uint mb[2 * Q_IDX_BLOCKS], lb[2][Q_IDX_BLOCKS];
  uint r = get_group_id(0), lid = get_local_id(0);
  ROW_OR_RETURN(r)
  uint nkv = plan->rows[r].pos + 1;
  __global uint *cells = cells_all + (ulong)r * Q_IDX_CELLS;
  if (nkv <= Q_IDX_CELLS) {
    for (uint i = lid; i < nkv; i += TOPK_WG)
      cells[i] = i;
    if (lid == 0) ncells[r] = nkv;
    return;
  }
  // The cards' lists (C is 1 or 2) are host memory: read in one round trip, a count and a pair per work-item (a list
  // has at most Q_IDX_BLOCKS < TOPK_WG pairs), with the blocks copied to local memory for the searches.
  __global const uint *c0 = cand_all + (ulong)r * Q_IDX_CAND, *c1 = cand_all + ((ulong)width + r) * Q_IDX_CAND;
  const bool has = lid < Q_IDX_BLOCKS;
  uint n0 = c0[0], n1 = C > 1 ? c1[0] : 0;
  uint2 p0 = has ? vload2(1 + lid, c0) : (uint2)(0), p1 = has && C > 1 ? vload2(1 + lid, c1) : (uint2)(0);
  if (lid < n0) lb[0][lid] = p0.x;
  if (lid < n1) lb[1][lid] = p1.x;
  barrier(CLK_LOCAL_MEM_FENCE);
  // The merged list, by block: each candidate's place is its rank in its own list plus the other list's candidates
  // of lower blocks.
  __global float *merged = merged_all + (ulong)r * 2 * Q_IDX_BLOCKS;
  const uint total = n0 + n1;
  if (lid < n0) {
    uint at = lid + idx_below(lb[1], n1, p0.x);
    mb[at] = p0.x;
    merged[at] = as_float(p0.y);
  }
  if (lid < n1) {
    uint at = lid + idx_below(lb[0], n0, p1.x);
    mb[at] = p1.x;
    merged[at] = as_float(p1.y);
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  __global uint *blocks = blocks_all + (ulong)r * Q_IDX_BLOCKS;
  topk_select(merged, total, Q_IDX_BLOCKS, blocks, 0, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid < Q_IDX_BLOCKS) {
    uint first = mb[blocks[lid]] * Q_IDX_BLOCK;
    for (uint k = 0; k < Q_IDX_BLOCK; k++) cells[lid * Q_IDX_BLOCK + k] = first + k;
  }
  const uint tail = nkv % Q_IDX_BLOCK;
  if (lid < tail) cells[Q_IDX_TOPK + lid] = nkv - tail + lid;
  if (lid == 0) ncells[r] = Q_IDX_TOPK + tail;
}

// Attention over the chosen cells (3.5) and the output gate (3.6), split so every core has work: work-group (KV
// head, row, s) takes cells [s * ATT_SPLIT, +ATT_SPLIT), found through the page table pt, for the ATT_GQA query heads
// of that KV head, loading K and V once for all of them, and writes each head's unnormalised output, max and sum into
// part (ATT_PART floats a head and split); attn_merge combines the splits in order. Groups (nkv, width, ATT_SPLITS),
// 256.
REQD_SG __kernel void attn_split(__global const float *Q, __global const uchar *kc, __global const uchar *vc,
                                 __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells_all,
                                 __global const uint *ncells, __global const StepPlan *plan, __global float *part,
                                 __global const uint *where) {
  __local float q[ATT_GQA][ATT_D], p[ATT_GQA][ATT_SPLIT];
  __local uint cl[ATT_SPLIT];
  attn_split_impl(Q, kc, vc, pt, npp, nq, nkv, cells_all, ncells, plan, part, where, q, p, cl);
}

// The splits of attn_split combined in order, then the output gate; unless oa is null, the rows also go to oa as a8
// (a8.h; rows nq 256 + nq 32 bytes apart). Groups (nq, width), 256.
REQD_SG __kernel void attn_merge(__global const float *Q, uint nq, __global const uint *ncells,
                                 __global const StepPlan *plan, __global const float *part, __global float *out,
                                 __global uchar *oa) {
  __local float os[ATT_D];
  attn_merge_impl(Q, nq, ncells, plan, part, out, oa, os);
}

// The MoE block (section 4)

// The router (4.2), a sub-group per row so nothing waits on a work-group barrier: softmax over the expert logits (rl rows
// hold them, then the shared expert's gate), the Q_USED largest, weights renormalised, into ids, w and slots at r * Q_USED
// (slot_map: an int per expert, negative when not cached), the uncached count into nmiss[r]. With jobs (card 0), row
// r's MissJob gets the misses and x when there are any, then the step's number. Groups (width), 16.
REQD_SG __kernel void router(__global const float *rl, __global const int *slot_map, __global const float *x,
                             __global int *ids_all, __global float *w_all, __global int *slots_all,
                             __global uint *nmiss, __global MissJob *jobs, __global const StepPlan *plan, uint experts) {
  __local uint2 cand[RT_SLM];
  const uint r = get_group_id(0);
  ROW_OR_RETURN(r)
  route(r, rl, slot_map, x, ids_all, w_all, slots_all, nmiss, jobs ? jobs + r : 0, plan, cand, experts);
}

// Waits for the CPU's answer to a layer's MissJobs (card 0): returns at once when no row had a miss (the skip); else
// spins on the answer's flag with a system-scope acquire fence before each volatile load, the only form that always
// sees the CPU's store (docs/measurements/MEASUREMENTS.md#2026-10-11-doorbell). Bounded: gives up after 2^30 polls and sets *stuck.
// One work-item.
__kernel void cpu_wait(__global const uint *nmiss, __global const uint *ans_seq, __global const StepPlan *plan,
                       __global uint *stuck) {
  uint any = 0;
  for (uint r = 0; r < plan->nrows; r++) any += nmiss[r];
  if (any == 0) return;
  const uint want = plan->step;
  for (uint i = 0; i < (1u << 30); i++) {
    svm_acquire_fence();
    if (*(volatile __global const uint *)ans_seq == want) return;
  }
  *stuck = 1;
}

// This card's partial sum of the block (4.3, 4.4) for row r: the cached experts' outputs y[r][k] weighted in rank
// order, the shared expert's s gated by sigma(the router's last logit), and on card 0 the CPU's sum for the misses
// (cpu, else null) when the row had any. Groups (Q_EMBD / 64, width), 64.
__kernel void moe_combine(__global const float *y, __global const float *w, __global const int *slots,
                          __global const float *s, __global const float *rl, __global const float *cpu,
                          __global const uint *nmiss, __global const StepPlan *plan, __global float *out, uint experts) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  float acc = 0.0f;
  for (uint k = 0; k < Q_USED; k++)
    if (slots[r * Q_USED + k] >= 0) acc += w[r * Q_USED + k] * y[((ulong)r * Q_USED + k) * Q_EMBD + i];
  acc += sigmoid(rl[(ulong)r * (experts + 1) + experts]) * s[(ulong)r * Q_EMBD + i];
  if (cpu && nmiss[r] > 0) {
    svm_acquire_fence();
    acc += ((volatile __global const float *)cpu)[(ulong)r * Q_EMBD + i];
  }
  out[(ulong)r * Q_EMBD + i] = acc;
}

REQD_SG __kernel void moe_group(__global const int *slots, __global const StepPlan *plan, __global MoeGroup *groups,
                                __global uint *ngroups) {
  __local int sl[MG_WG];
  __local uint scan[MG_SCAN_SLM];
  group_slots(slots, plan, groups, ngroups, sl, scan);
}

// The fused router's single sub-group groups the row's slots, including repeated slots.
static inline void group_router_row(int slot, __global MoeGroup *groups, __global uint *ngroups) {
  const uint a = sg_lane();
  const int s = a < Q_USED ? slot : -1;
  uint leader = a, rank = 0, cnt = 0;
  for (uint b = 0; b < Q_USED; b++) {
    const int sb = sub_group_broadcast(s, b);
    if (s >= 0 && sb == s) {
      if (b < a) {
        if (leader == a) leader = b;
        rank++;
      } else {
        cnt++;
      }
    }
  }
  const uint head = s >= 0 && leader == a;
  const uint g = (uint)sg_shuffle_ul((ulong)sub_group_scan_exclusive_add(head), leader);
  if (s >= 0) {
    groups[g].asg[rank] = a;
    if (head) {
      groups[g].slot = s;
      groups[g].n = cnt;
    }
  }
  const uint ng = sub_group_reduce_add(head);
  if (a == 0) *ngroups = ng;
}

// One group per step routes rows, then groups the slots. At the tuned width with a single row, sub-groups 0..2
// split selection, softmax and the slot-map copy. Others copy x to the job. Sub-group 0 publishes after the barrier.
REQD_SG __kernel void router_group(__global const float *rl, __global const int *slot_map, __global const float *x,
                                   __global int *ids_all, __global float *w_all, __global int *slots_all,
                                   __global uint *nmiss, __global MissJob *jobs, __global const StepPlan *plan,
                                   __global MoeGroup *groups, __global uint *ngroups, uint experts) {
  __local int sl[MG_WG];
  __local uint scan[MG_SCAN_SLM];
  __local uint2 cand[STEP_ROWS * RT_SLM];
  __local int sm[RT_EXPERTS];
  __local float2 ms;
  const uint sg = sg_id(), lane = sg_lane();
  if (plan->nrows == 1 && experts == RT_EXPERTS) {
    uint2 win = (uint2)(0, 0);
    if (sg == 0) {
      uint key[RT_PER];
      for (uint j = 0; j < RT_PER; j++) key[j] = topk_key(rl[lane + SG_SIZE * j]);
      win = rt_top(key, cand);
    } else if (sg == 1) {
      const float2 v = rt_softmax(rl, false);
      if (lane == 0) ms = v;
    } else if (sg == 2) {
      for (uint j = 0; j < RT_PER; j++) sm[lane + SG_SIZE * j] = slot_map[lane + SG_SIZE * j];
    } else if (jobs) {
      for (uint i = get_local_id(0) - 3 * SG_SIZE; i < Q_EMBD / 4; i += MG_WG - 3 * SG_SIZE)
        vstore4(vload4(i, x), i, jobs->x);
      svm_release_fence();
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (sg != 0) return;
    const int id = (int)win.y, slot = lane < Q_USED ? sm[id] : 0;
    const uint n = rt_finish(0, id, rt_value(win.x), slot, ms, ids_all, w_all, slots_all, nmiss, jobs);
    if (jobs) rt_publish(jobs, n, plan);
    group_router_row(slot, groups, ngroups);
    return;
  }
  if (sg < plan->nrows)
    route(sg, rl, slot_map, x, ids_all, w_all, slots_all, nmiss, jobs ? jobs + sg : 0, plan, cand + sg * RT_SLM,
          experts);
  barrier(CLK_GLOBAL_MEM_FENCE);
  group_slots(slots_all, plan, groups, ngroups, sl, scan);
}

// swiglu_rows, stored only as a8 (a8.h) into ha (rows ff + ff / 8 bytes apart): silu(g) * u for 32 of a row's ff
// values (ff a multiple of 32) per sub-group, two per lane. Groups (ceil(ff / 128), width), 64.
REQD_SG __kernel void swiglu_a8(__global const float *g, __global const float *u, uint ff, __global const StepPlan *plan,
                                __global uchar *ha) {
  const uint r = get_group_id(1), unit = get_group_id(0) * 4 + sg_id();
  ROW_OR_RETURN(r)
  if (unit >= ff / 32) return;
  const ulong i = (ulong)r * ff + 32 * unit + 2 * sg_lane();
  a8_store((float2)(silu(g[i]) * u[i], silu(g[i + 1]) * u[i + 1]), ha + (ulong)r * (ff + ff / 8), ff, unit);
}

// silu(g) * u for the shared expert's ff values of each row. Groups (ceil(ff / 64), width), 64.
__kernel void swiglu_rows(__global const float *g, __global const float *u, uint ff, __global const StepPlan *plan,
                          __global float *h) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  if (i < ff) h[(ulong)r * ff + i] = silu(g[(ulong)r * ff + i]) * u[(ulong)r * ff + i];
}
// The PLE module on layer 1 (MODEL_IO.md, 1.3). k rows = W_k u (Q_HC x Q_EMBD), v rows = W_v u (Q_EMBD).

#include "qwen-family/ple.h"

__kernel void ple_gate(__global const float *k, __global const float *R, __global const float *gk,
                       __global const float *gq, __global const StepPlan *plan, __global float *gates) {
  __local float red[64];
  ple_gate_row(k, R, gk, gq, plan->nrows, gates, red);
}

__kernel void ple_norm(__global const float *v, __global const float *gates, __global const float *gc,
                       __global const StepPlan *plan, __global float *N) {
  __local float red[64];
  ple_norm_row(v, gates, gc, plan->nrows, N, red);
}

__kernel void ple_conv(__global const float *N, __global const float *v, __global const float *gates,
                       __global const float *w, __global float *hist, ulong slot_stride,
                       __global const StepPlan *plan, __global float *R) {
  ple_history_step(N, v, gates, w, hist, slot_stride, plan, R);
}

// The commit of a window's PLE history, run by run. Groups Q_HC_DIM / 64, 64.
__kernel void ple_commit(__global const float *N, __global float *hist, ulong slot_stride,
                         __global const CommitPlan *cp) {
  uint ch = get_global_id(0);
  for (uint k = 0; k < cp->nruns; k++) {
    __global const CommitRun *run = cp->runs + k;
    __global float *h = hist + run->slot * slot_stride;
    for (uint r = 0; r < run->n; r++)
      h[((run->pos0 + r) % 9) * Q_HC_DIM + ch] = N[(ulong)(run->row0 + r) * Q_HC_DIM + ch];
  }
}
// The draft (MTP) layer's own steps (MODEL_IO.md, section 3); its decoder layer runs on the kernels above.

// mtp_norm_e: out[r] = RMSNorm(e[r]) * g over the token's embedding. Groups (width), 256.
__kernel void mtp_norm_e(__global const float *e, __global const float *g, __global const StepPlan *plan,
                         __global float *out) {
  __local float red[64];
  uint r = get_group_id(0);
  ROW_OR_RETURN(r)
  __global const float *x = e + (ulong)r * Q_EMBD;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) ss += x[i] * x[i];
  float rs = rsqrt(wg_sum(ss, red) / (float)Q_EMBD + Q_EPS);
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) out[(ulong)r * Q_EMBD + i] = x[i] * rs * g[i];
}

// mtp_norm_h: out[r] = RMSNorm(H[src_row(r)]) * g over all Q_HC_DIM values at once (not per stream). src_row: rows of
// H in order, or from the MTP pass's source map. Groups
// (width), 256.
__kernel void mtp_norm_h(__global const float *H, __global const float *g, uint chain, __global const StepPlan *plan,
                         __global float *out) {
  __local float red[64];
  uint r = get_group_id(0);
  ROW_OR_RETURN(r)
  __global const float *x = H + (ulong)(chain ? q_mtp_source(plan->pad, plan->pad2[0], r) : r) * Q_HC_DIM;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_HC_DIM; i += get_local_size(0)) ss += x[i] * x[i];
  float rs = rsqrt(wg_sum(ss, red) / (float)Q_HC_DIM + Q_EPS);
  for (uint i = get_local_id(0); i < Q_HC_DIM; i += get_local_size(0)) out[(ulong)r * Q_HC_DIM + i] = x[i] * rs * g[i];
}

// R[r][s] = hs[r][s] + e[r] for each stream s. Groups (Q_HC_DIM / 64, width), 64.
__kernel void mtp_sum(__global const float *hs, __global const float *e, __global const StepPlan *plan,
                      __global float *R) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  R[(ulong)r * Q_HC_DIM + i] = hs[(ulong)r * Q_HC_DIM + i] + e[(ulong)r * Q_EMBD + i % Q_EMBD];
}

// The cells a draft row attends to: the last min(Q_IDX_CELLS, positions since first[slot]) up to its own, densely.
// Groups (width), 256.
__kernel void mtp_cells(__global const uint *first, __global const StepPlan *plan, __global uint *cells_all,
                        __global uint *ncells) {
  uint r = get_group_id(0);
  ROW_OR_RETURN(r)
  uint pos = plan->rows[r].pos, f = min(first[plan->rows[r].slot], pos);
  uint n = min((uint)Q_IDX_CELLS, pos + 1 - f);
  __global uint *cells = cells_all + (ulong)r * Q_IDX_CELLS;
  for (uint i = get_local_id(0); i < n; i += get_local_size(0)) cells[i] = pos + 1 - n + i;
  if (get_local_id(0) == 0) ncells[r] = n;
}
#include "qwen-family/stream.h"

REQD_SG __kernel void kvs_claim(__global const uint *pt, uint npp, uint npages, __global const uint *cells_all,
                                __global const uint *ncells, __global const StepPlan *plan, __global uint *where,
                                __global uint *spage, __global uint *ref, __global uint *mark, __global uint *kst,
                                uint ahead, __global uint *miss, uint maxmiss) {
  __local uint nm;
  kvs_claim_core(pt, npp, npages, cells_all, ncells, plan, where, spage, ref, mark, kst, ahead, miss, maxmiss, &nm, 0);
}

// Staged KV streaming variant: publishes the missed page ids and signals the host doorbell `req` (`[seq, nmiss, pages...]`).
REQD_SG __kernel void kvs_claim_staged(__global const uint *pt, uint npp, uint npages, __global const uint *cells_all,
                                       __global const uint *ncells, __global const StepPlan *plan,
                                       __global uint *where, __global uint *spage, __global uint *ref,
                                       __global uint *mark, __global uint *kst, uint ahead, __global uint *miss,
                                       uint maxmiss, __global uint *req) {
  __local uint nm;
  kvs_claim_core(pt, npp, npages, cells_all, ncells, plan, where, spage, ref, mark, kst, ahead, miss, maxmiss, &nm, req);
}

// One-work-item doorbell wait until the CPU has populated kvs_stage_ with kst[2] missed pages.
__kernel void kvs_wait_staged(__global const uint *kst, uint maxmiss, __global const uint *ans,
                              __global const StepPlan *plan, __global uint *stuck) {
  if (min(kst[2], maxmiss) == 0) return;
  if (!svm_wait_flag(ans, plan->step, 1u << 30)) *stuck = 1;
}

// The ring's size set to R: the slots from R up give up their pages, and the hand comes back inside. Between steps.
// One work-group of 1024.
REQD_SG __kernel void kvs_trim(__global uint *where, __global uint *spage, __global uint *ref, __global uint *kst, uint R) {
  const uint old = kst[4];
  for (uint s = R + get_local_id(0); s < old; s += get_local_size(0)) {
    const uint p = spage[s];
    if (p != KV_NO_PAGE && where[p] == s) where[p] = KV_NO_PAGE;
    spage[s] = KV_NO_PAGE;
    ref[s] = 0;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);  // every lane has read the old size
  if (get_local_id(0) == 0) {
    if (kst[0] >= R) kst[0] = 0;
    kst[4] = R;
  }
}

// A slot's first `pages` logical pages leave the ring: their slots are free for the next claims. Between steps.
// Groups (any), 256.
__kernel void kvs_drop(__global const uint *pt, uint npp, uint npages, uint slot, uint pages, __global uint *where,
                       __global uint *spage, __global uint *ref) {
  for (uint lp = get_global_id(0); lp < pages && lp < npp; lp += get_global_size(0)) {
    const uint p = pt[slot * npp + lp];
    if (p >= npages) continue;
    const uint s = where[p];
    if (s == KV_NO_PAGE) continue;
    where[p] = KV_NO_PAGE;
    spage[s] = KV_NO_PAGE;
    ref[s] = 0;
  }
}

// The missed pages' K and V from the host copies into their resident slots. Groups (any), 64; group g copies misses
// g, g + groups, ...
__kernel void kvs_gather(__global const uchar *kh, __global const uchar *vh, __global uchar *kc, __global uchar *vc,
                         uint nkv, __global const uint *kst, __global const uint *miss, uint maxmiss) {
  kvs_gather_core(kh, vh, kc, vc, nkv, kst, miss, maxmiss, false);
}

// Staged KV streaming variant: copies compact missed pages 0 .. n - 1 from pinned host staging buffers kh, vh.
__kernel void kvs_gather_staged(__global const uchar *kh, __global const uchar *vh, __global uchar *kc,
                                __global uchar *vc, uint nkv, __global const uint *kst, __global const uint *miss,
                                uint maxmiss) {
  kvs_gather_core(kh, vh, kc, vc, nkv, kst, miss, maxmiss, true);
}
