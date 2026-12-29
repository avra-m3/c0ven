// Recorded MTP passes for catch-up and chained proposals.
// Cell i pairs the target's final residual at i with the token at i + 1 to predict the token at i + 2.
#include <algorithm>
#include <stdexcept>

#include "ggml.h"
#include "models/qwen4/model.h"
#include "models/shared/qwen-family/card.h"
#include "models/shared/decode_exchange.h"

namespace engine::qwen4 {

using namespace qwen_family::detail;

// One MTP pass of W rows: catch-up (hidden from the main model's final residuals of the last decode step, card.R row
// from the source map) or, with chain, one draft step (hidden from that row of the MTP's own residual R before
// it). Every row writes its cell; the plan's first Wr rows (mrest_) then run the rest of the layer and the head. Wr 0
// writes cells only. Each row's cell is written before any row attends, so the rows may come in any order.
void Model::record_mtp(Card &card, uint32_t W, uint32_t Wr, bool chain) {
  MtpCard &M = *card.mtp;
  const auto &s = *mtp_shape_;
  const auto &split = mtp_split_;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, E = s.target.embd;
  auto common = [&](const char *name) { return kernel(card.dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(card.dev, rows_module(s.module, W), name); };
  // The kernels read the plans from the card's copies, as the decode step's do.
  const StepPlan *pl = M.plan, *pr = Wr < W ? M.rest : M.plan;
  const uint32_t *nrows = &M.plan->nrows, *nrest = &pr->nrows;
  const float one = 1.0f, quarter = 1.0f / (float)s.target.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1, from_pad = 1;
  L.copy(M.plan, mplan_, sizeof(StepPlan));
  if (pr != pl) L.copy(M.rest, mrest_, sizeof(StepPlan));
  // The BF16 products on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), as the decode step's
  // (docs/measurements/MEASUREMENTS.md#2026-10-16-draft-layer-xmx). Every product here has 128 rows or more: K split in 4.
  uint16_t *no_yb = nullptr;
  auto bf16mv = [&](uint32_t width, const uint16_t *Wt, uint32_t rows, uint32_t K, const uint16_t *xb,
                    const uint32_t *ntok, float *y, ze_event_handle_t signal = nullptr) {
    const auto mv = kernel_layout::select_mv_xmx(lib_->arch(card.dev), rows, K, 4u);
    L.launch(kernel(card.dev, rows_module("common", width), mv.entry),
             {Wt, rows, K, K, xb, ntok, y, rows, zero, one, rows, mv.ksplit, no_yb}, mv.groups_n(rows), 1, 1,
             mv.local_x, 1, 1, signal);
  };
  auto to_bf16 = [&](const float *x, uint32_t K, const uint32_t *ntok, uint16_t *xb, uint32_t width) {
    L.launch(common("to_bf16_rows"), {x, K, K, ntok, xb}, K / 64, width, 1, 64);
  };
  const uint32_t lw = s.hc_lr + s.target.hc, post = s.hc_lr;
  // The hyper-connection mix into card.x, its a8 card.xa8 and its bf16 card.xbf16, as the decode step's hc_mix.
  auto hc_mix = [&](const float *norm, const uint16_t *down, const uint16_t *up, float *lri, uint32_t down_rows,
                    const StepPlan *p, uint32_t w) {
    L.launch(q4("rms_norm"), {M.R, norm, p, card.n, card.xb16}, s.target.hc, w, 1, 256);
    const auto hc_mv = kernel_layout::select_mv_xmx(lib_->arch(card.dev), down_rows, s.hc_dim(), 8u);
    L.launch(common(hc_mv.entry), {down, down_rows, s.hc_dim(), s.hc_dim(), card.xb16, &p->nrows, lri,
                                   lw, mode_silu, quarter, post, hc_mv.ksplit, card.lrb16},
             hc_mv.groups_n(down_rows), 1, 1, hc_mv.local_x);
    const auto up_mix = kernel_layout::select_hc_up_mix(lib_->arch(card.dev));
    L.launch(q4(up_mix.entry), {up, card.lrb16, card.n, p, card.x, card.xa8, card.xbf16},
             up_mix.groups_x(s.hc_dim()), 1, 1, up_mix.local_x);
  };
  const uint32_t rows_apart = STEP_MAX_ROWS;
  auto exchange = [&](uint32_t which, float *partials, const float *inj) {
    if (C > 1) L.wait({(*mevents_)[which * C + (1 - c)]});
    L.launch(q4("hc_combine"), {partials, C, rows_apart, inj, lw, pr, M.R}, E / 64, Wr, 1, 64);
  };

  // The input (MODEL_IO.md, 3, steps 1-3).
  L.launch(q4("mtp_norm_e"), {membed_, M.ge, pl, M.en}, W, 1, 1, 256);
  to_bf16(M.en, E, nrows, card.xbf16, W);
  bf16mv(W, M.fc_e, E, E, card.xbf16, nrows, M.e);
  L.launch(q4("mtp_norm_h"), {chain ? M.R : card.R, M.gh, from_pad, pl, M.hn}, W, 1, 1, 256);
  // Batch the residual streams without changing how each stream's projection sums are split (ADR-0016).
  const uint32_t stream_rows = s.target.hc * W;
  to_bf16(M.hn, E, M.counts + stream_rows, card.xb16, stream_rows);
  for (uint32_t r0 = 0; r0 < stream_rows; r0 += STEP_MAX_ROWS) {
    const uint32_t count = std::min<uint32_t>(STEP_MAX_ROWS, stream_rows - r0);
    const size_t offset = (size_t)r0 * E;
    bf16mv(count, M.fc_h, E, E, card.xb16 + offset, M.counts + count, M.hs + offset);
  }
  L.launch(q4("mtp_sum"), {M.hs, M.e, pl, M.R}, s.hc_dim() / 64, W, 1, 64);
  // Attention, densely over its own cells: every row's K and V into its cell, then the rest's rows attend.
  hc_mix(M.hc_norm[0], M.hc_down[0], M.hc_up[0], card.inj[0], lw, pl, W);
  bf16mv(W, M.q, split.nq * 2 * s.head_dim, E, card.xbf16, nrows, card.Q);
  bf16mv(W, M.k, split.nkv * s.head_dim, E, card.xbf16, nrows, card.Kt);
  bf16mv(W, M.v, split.nkv * s.head_dim, E, card.xbf16, nrows, card.Vt);
  // The draft layer's KV is not paged: no table, and each slot's own run of pages (layout.h).
  const uint32_t *no_table = nullptr, mnpp = opt_.max_ctx / KV_PAGE_CELLS;
  const uint8_t *no_kv = nullptr;  // the draft layer's KV is not streamed
  // No YaRN: the layer attends only over the window's own cells, far inside the trained distances (ADR-0073).
  L.launch(q4("attn_prep"), {card.Q, card.Kt, card.Vt, M.qn, M.kn, split.nq, split.nkv, M.kc, M.vc, no_table, mnpp, pl,
                             rope_, no_kv, no_kv, no_table, 1.0f, yarn_low_, yarn_high_},
             split.nq + split.nkv, W, 1, s.head_dim);
  if (Wr > 0) {
    L.launch(q4("mtp_cells"), {M.first, pr, card.cells, card.ncells}, Wr, 1, 1, 256);
    L.launch(q4("attn_split"), {card.Q, M.kc, M.vc, no_table, mnpp, split.nq, split.nkv, card.cells, card.ncells, pr,
                                card.att, no_table}, split.nkv, Wr, s.att_splits, s.head_dim);
    uint8_t *no_a8 = nullptr;
    L.launch(q4("attn_merge"), {card.Q, split.nq, card.ncells, pr, card.att, card.o, no_a8}, split.nq, Wr, 1,
             s.head_dim);
    const shared::DecodeGroup group{c, C};
    const auto p1 = group.staged(card.yo, mex1_, 0, (size_t)STEP_MAX_ROWS * E, (*mevents_)[c]);
    to_bf16(card.o, split.nq * s.head_dim, nrest, card.xb16, Wr);
    bf16mv(W, M.o, E, split.nq * s.head_dim, card.xb16, nrest, p1.output, p1.signal());
    exchange(0, p1.rows, card.inj[0] + s.hc_lr);
    // The MoE block: every expert on the cards.
    hc_mix(M.hc_norm[1], M.hc_down[1], M.hc_up[1], card.inj[1], lw, pr, Wr);
    bf16mv(W, M.router, s.experts + 1, E, card.xbf16, nrest, card.rl);
    uint32_t *nmiss = card.nmiss;  // scratch: the MTP has no misses
    MissJob *nojobs = nullptr;
    L.launch(q4("router"), {card.rl, M.slot_map, card.x, card.ids, card.w, card.slots, nmiss, nojobs, pr, s.experts},
             Wr, 1, 1, lib_->arch(card.dev).vector_sg);
    L.launch(q4("moe_group"), {card.slots, pr, card.groups, card.ngroups}, 1, 1, 1, group_wg(W));
    {
      const uint32_t gqk = quant_block_values(s.gu_type);
      uint32_t gbpr = E / gqk, xs = (uint32_t)a8_bytes(E), per = s.used, K = E;
      L.launch(kernel(card.dev, mv_module(s.gu_type, 16), "moe_gate_up_g"),
               {M.cache, split.slot_bytes, card.groups, card.ngroups, split.ff, gbpr, split.up_off, card.xa8, K, xs, per, card.h,
                card.grids}, (split.ff + 3) / 4, Wr * s.used, 1, 64);
      L.launch(common("quantize_a8"), {card.h, split.ff, split.ff, Wr * s.used, card.ha8},
               (split.ff / 32 * Wr * s.used + 3) / 4, 1, 1, 64);
      const uint32_t dqk = quant_block_values(s.down_type);
      uint32_t dbpr = split.ff / dqk, stride = (uint32_t)a8_bytes(split.ff);
      L.launch(kernel(card.dev, mv_module(s.down_type, 4), "moe_down_g"),
               {M.cache, split.slot_bytes, card.groups, card.ngroups, E, dbpr, split.down_off, card.ha8, split.ff, stride, card.y,
                card.grids}, (E + 15) / 16, Wr * s.used, 1, 64);
    }
    bf16mv(W, M.sh_gate, split.ff, E, card.xbf16, nrest, card.shg);
    bf16mv(W, M.sh_up, split.ff, E, card.xbf16, nrest, card.shu);
    L.launch(q4("swiglu_rows"), {card.shg, card.shu, split.ff, pr, card.shh}, (split.ff + 63) / 64, Wr, 1, 64);
    to_bf16(card.shh, split.ff, nrest, card.xb16, Wr);
    bf16mv(W, M.sh_down, E, split.ff, card.xb16, nrest, card.s);
    const auto p2 = group.staged(card.yo, mex2_, 0, (size_t)STEP_MAX_ROWS * E, (*mevents_)[C + c]);
    const float *nocpu = nullptr;
    L.launch(q4("moe_combine"), {card.y, card.w, card.slots, card.s, card.rl, nocpu, nmiss, pr, p2.output, s.experts},
             E / 64, Wr, 1, 64, 1, 1, p2.signal());
    exchange(1, p2.rows, card.inj[1] + s.hc_lr);
    // The MTP's own final mixer, then the main head (step 5), from its residual R (kept for the next draft step).
    hc_mix(M.mx_norm, M.mx_down, M.mx_up, card.lr, s.hc_lr, pr, Wr);
    matvec(L, card, card.head, card.xa8, card.logits, Wr, nrest);
    uint32_t *ti = mtop_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
    float *tv = mtop_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
    L.launch(common("topk_rows"), {card.logits, card.vocab_n, card.vocab_n, opt_.candidates, card.vocab0, nrest, ti, tv,
                                   mtop_n_ + (size_t)c * STEP_MAX_ROWS}, Wr, 1, 1, 1024);
  }
  L.close();
  if (chain)
    M.chains[W] = std::move(list);
  else
    M.lists[W * 16 + Wr] = std::move(list);
}

}  // namespace engine::qwen4
