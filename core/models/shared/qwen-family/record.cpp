// Command lists for a Qwen decode width and for committing accepted rows.
#include "models/shared/decode_exchange.h"
#include "models/shared/qwen-family/card.h"

namespace engine::qwen_family {

using namespace detail;

void Runtime::record_step(Card &card, const DecodeLayout &layout, uint32_t width, StepVariant variant) {
  record_list(card, layout, width, variant, true);
  if (kv_res_) record_list(card, layout, width, variant, false);  // the pages are already claimed
}

// A list reads up to W rows from the plan, omitting the head if another prompt window follows.
void Runtime::record_list(Card &card, const DecodeLayout &layout, uint32_t W, StepVariant variant, bool kvs) {
  const bool head = variant != StepVariant::prompt, tiled_gdn = variant == StepVariant::tiled;
  const uint32_t key = step_list_key(W, kvs, head, tiled_gdn);
  const auto parts = decode_.group(kvs, card.l0, card.l1);
  const bool host_events = !parts.empty();
  // Not in order: the launches between L.together(true) and L.together(false) read the same inputs and write their
  // own outputs, so they may run side by side; each other command waits for those before it.
  std::unique_ptr<ze::List> list;
  if (host_events) {
    if (!card.step_queue) card.step_queue = std::make_unique<ze::Queue>(*rt_, card.dev, false, false);
    list = std::make_unique<ze::List>(*rt_, *card.step_queue);
  } else {
    list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular, false, false);
  }
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, dev = card.dev;
  auto common = [&](const char *name) { return kernel(dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(dev, rows_module(layer_module_, W), name); };
  const float one = 1.0f, quarter = 1.0f / (float)shape_.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1;
  // The kernels read the plan from the card's copy: a word in host memory makes each launch slower
  // (docs/measurements/MEASUREMENTS.md#2026-10-16-bf16-products-occupancy).
  const StepPlan *plan = card.plan;
  const uint32_t *nrows = &plan->nrows;

  if (opt_.trace) {
    card.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(8192 * 8));
    L.trace(card.trace[key], 8192);
  }
  L.copy(card.plan, plan_, sizeof(StepPlan));
  // The BF16 products, on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), as the reference rounds a
  // BF16 product's activation (docs/spec/MODEL_LAYER.md, section 6) and the prompt path's gemm_bf16 takes it. K split
  // in 4, or in 16 for a few rows.
  uint16_t *no_yb = nullptr;
  auto bf16mv = [&](const uint16_t *W_, uint32_t rows, uint32_t K, const uint16_t *xb, float *y) {
    const auto mv = kernel_layout::select_mv_xmx(lib_->arch(dev), rows, K);
    if (opt_.trace) L.label(std::string(mv.entry) + " " + std::to_string(rows) + "x" + std::to_string(K));
    L.launch(common(mv.entry), {W_, rows, K, K, xb, nrows, y, rows, zero, one, rows, mv.ksplit, no_yb},
             mv.groups_n(rows), 1, 1, mv.local_x);
  };
  auto quant = [&](const float *x, uint32_t K, uint32_t ntok, uint8_t *out) {
    uint32_t units = K / 32 * ntok;
    L.launch(common("quantize_a8"), {x, K, K, ntok, out}, (units + 3) / 4, 1, 1, 64);
  };
  // The hyper-connection down and inject rows are adjacent, so a single product writes both to lri.
  // normed: the exchange before this mix did the norm (hc_combine_norm).
  auto hc_mix = [&](const float *norm, const uint16_t *down, const uint16_t *up, float *lri, bool normed) {
    const uint32_t post = shape_.hc_lr, lw = shape_.hc_lr + shape_.hc;
    if (!normed) L.launch(q4("rms_norm"), {card.R, norm, plan, card.n, card.xb16}, shape_.hc, W, 1, 256);
    // On the XMX units, with bf16 activations as the reference's BF16 products take them: the norm wrote xb16, and
    // the down product writes lr as bf16 for the up product. K split in 8, faster than 16 for 1-8 rows
    // (docs/measurements/MEASUREMENTS.md#2026-10-15-hc-down-split).
    const auto hc_mv = kernel_layout::select_mv_xmx(lib_->arch(dev), lw, shape_.hc_dim(), 8u);
    if (opt_.trace) L.label(std::string(hc_mv.entry) + " down");
    L.launch(common(hc_mv.entry), {down, lw, shape_.hc_dim(), shape_.hc_dim(), card.xb16, nrows, lri, lw, mode_silu,
                                   quarter, post, hc_mv.ksplit, card.lrb16}, hc_mv.groups_n(lw), 1, 1, hc_mv.local_x);
    const auto up_mix = kernel_layout::select_hc_up_mix(lib_->arch(dev));
    L.launch(q4(up_mix.entry), {up, card.lrb16, card.n, plan, card.x, card.xa8, card.xbf16},
             up_mix.groups_x(shape_.hc_dim()), 1, 1, up_mix.local_x);
  };
  // next_norm: the norm of the block that follows, done with the combine, or null.
  auto exchange = [&](float *partials, uint32_t layer, uint32_t base, const float *inj, const float *next_norm) {
    if (C > 1) L.wait({(*events_)[ev(layer, base + (1 - c))]});
    const uint32_t lw = shape_.hc_lr + shape_.hc;
    const uint32_t rows_apart = STEP_MAX_ROWS;
    if (next_norm && layout.split_combine) {
      // Spread the combine across columns and read each partial once for all four streams.
      L.launch(q4("hc_combine_pair"), {partials, C, rows_apart, inj, lw, plan, card.R}, shape_.embd / 64, W, 1, 64);
      L.launch(q4("rms_norm"), {card.R, next_norm, plan, card.n, card.xb16}, shape_.hc, W, 1, 256);
    } else if (next_norm)
      L.launch(q4("hc_combine_norm"), {partials, C, rows_apart, inj, lw, next_norm, plan, card.R, card.n, card.xb16},
               shape_.hc, W, 1, 256);
    else
      L.launch(q4("hc_combine"), {partials, C, rows_apart, inj, lw, plan, card.R}, shape_.embd / 64, W, 1, 64);
  };
  const shared::DecodeGroup group{c, C};
  const size_t stride = (size_t)STEP_MAX_ROWS * shape_.embd;
  float *remote = C > 1 && card.p2p && W > 1 ? group_card(card.g, 1 - c).xp : nullptr;
  auto product = [&](uint32_t l, uint32_t part) {
    auto ready = C > 1 ? (*events_)[ev(l, part * C + c)] : nullptr;
    if (remote) return group.peer(card.xp, remote, part, stride, ready);
    return group.staged(card.yo, part ? ex2_ : ex1_, l * page_classes_ * stride, stride, ready, part == 0 && W > 1);
  };
  auto direct_handoff = [&](uint32_t g) {
    const uint32_t ng = g + 1, sw = group_width(g), dw = group_width(ng);
    for (uint32_t r = 0; r < dw; r++) {
      const uint32_t src_dev = groups_[g].devs[r < sw ? r : 0];
      if (!peer_access(src_dev, groups_[ng].devs[r])) return false;
    }
    return true;
  };
  auto out_product = [&](const Mat &m, const shared::DecodeExchange<float> &p) {
    matvec(L, card, m, card.oa8, p.output, W, nrows, p.signal());
    p.publish(L, (size_t)W * shape_.embd);
  };

  if (card.first()) {
    L.launch(q4("hc_init"), {embed_, plan, card.R}, shape_.hc_dim() / 64, W, 1, 64);
  } else {
    const uint32_t prev_g = card.g - 1;
    if (direct_handoff(prev_g)) {
      L.wait({(*events_)[handoff_ev(dev)]});
    } else {
      // Handoff events belong to the receiving group; a host copy is shared by all its cards.
      L.wait({(*events_)[handoff_ev(groups_[card.g].devs[0])]});
      L.copy(card.R, handoff_host_ + (size_t)prev_g * STEP_MAX_ROWS * shape_.hc_dim(),
             (size_t)W * shape_.hc_dim() * 4);
    }
  }
  if (df_on_ && card.last() && ngroups() > 1) {
    std::vector<ze_event_handle_t> taps;
    for (uint32_t k = 0; k < dfc_.shape.layers; k++)
      if (dfc_.targets[k] < card.l0) taps.push_back((*events_)[df_tap_ev(k)]);
    if (!taps.empty()) {
      for (ze_event_handle_t e : taps) L.wait({e});
      L.copy(card.df->feat, df_feat_host_, (size_t)W * dfc_.shape.feat_dim() * 2);
    }
  }
  auto tap = [&](uint32_t layer, const void *source) {
    if (!card.last() && c) return;
    for (uint32_t k = 0; k < dfc_.shape.layers; k++) {
      if (layer != dfc_.targets[k]) continue;
      auto *dst = card.last() ? card.df->feat : df_feat_host_;
      L.launch(kernel(dev, df_module_, "df_feat"), {source, k, plan, dst, dfc_.shape.feat_dim()},
               shape_.embd / layout.feature_cols, W, 1, 64, 1, 1, card.last() ? nullptr : (*events_)[df_tap_ev(k)]);
    }
  };
  bool normed = false;  // the layer's first norm done by the exchange before it
  size_t mi = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    Layer &Ly = card.layers[l];
    if (l == 1) {  // the PLE module (MODEL_IO.md, 1.3), after the host has read the rows (ADR-0015)
      L.wait({(*events_)[ngram_ev()]});
      L.launch(common("to_bf16_rows"), {ngram_u_, shape_.embd, shape_.embd, nrows, card.ngb16}, shape_.embd / 64, W,
               1, 64);
      bf16mv(card.ple_k, shape_.hc_dim(), shape_.embd, card.ngb16, card.pk);
      bf16mv(card.ple_v, shape_.embd, shape_.embd, card.ngb16, card.pv);
      L.launch(q4("ple_gate"), {card.pk, card.R, card.ple_gk, card.ple_gq, plan, card.gates}, shape_.hc, W, 1, 256);
      L.launch(q4("ple_norm"), {card.pv, card.gates, card.ple_gc, plan, card.N}, shape_.hc, W, 1, 256);
      L.launch(q4("ple_conv"), {card.N, card.pv, card.gates, card.ple_conv, card.ple_hist, card.ple_stride, plan, card.R},
               shape_.hc_dim() / 64, 1, 1, 64);
    }
    hc_mix(Ly.hc_norm[0], Ly.hc_down[0], Ly.hc_up[0], card.inj[0], normed);
    if (df_on_ && dfc_.feature == shared::DfFeature::attention_input) tap(l, card.xbf16);
    const auto p1 = product(l, 0);
    if (!Ly.attn) {
      L.together(true);
      matvec(L, card, Ly.qkv, card.xa8, card.m, W, nrows);
      matvec(L, card, Ly.z, card.xa8, card.z, W, nrows);
      bf16mv(Ly.ab, 2 * card.nvh, shape_.embd, card.xbf16, card.ab);
      L.together(false);
      // u, the gates and m stay in the layer's own buffers, for a window's commit.
      L.launch(q4("gdn_conv"), {card.m, Ly.conv, Ly.conv_state, Ly.conv_stride, card.nch, 2 * card.nkh, plan, Ly.wu,
                                Ly.wm}, card.nch / shape_.gdn_d, 1, 1, shape_.gdn_d);
      if (tiled_gdn) {
        L.launch(q4("gdn_recur_tiled"), {Ly.wu, card.nch, card.ab, Ly.A, Ly.dt, Ly.wgb, Ly.S, Ly.S_stride, card.nkh,
                                         card.nvh, plan, card.o}, card.nvh, W, layout.gdn_tiles,
                 shape_.gdn_d / layout.gdn_tiles * layout.gdn_parts);
        L.launch(q4("gdn_output"), {card.o, Ly.ssm_norm, card.z, card.nvh, plan, card.oa8}, card.nvh, W, 1,
                 shape_.gdn_d * layout.gdn_parts);
      } else {
        L.launch(q4("gdn_recur"), {Ly.wu, card.nch, card.ab, Ly.A, Ly.dt, Ly.wgb, card.z, Ly.S, Ly.S_stride, Ly.ssm_norm,
                                   card.nkh, card.nvh, plan, card.o, card.oa8}, card.nvh, W, 1, shape_.gdn_d * layout.gdn_parts);
      }
      out_product(Ly.out, p1);
    } else {
      L.together(true);
      matvec(L, card, Ly.q, card.xa8, card.Q, W, nrows);
      matvec(L, card, Ly.k, card.xa8, card.Kt, W, nrows);
      matvec(L, card, Ly.v, card.xa8, card.Vt, W, nrows);
      bf16mv(Ly.idx_w, shape_.idx_h * shape_.idx_d + shape_.idx_d, shape_.embd, card.xbf16, card.idxq);
      L.together(false);
      L.together(true);
      L.launch(q4(kv_staged_ ? "attn_prep_staged" : "attn_prep"),
               {card.Q, card.Kt, card.Vt, Ly.qn, Ly.kn, card.nq, card.nkv, Ly.kc, Ly.vc, card.ptab,
                npp_, plan, rope_, kv_staged_ ? dec_kv_out_k_[card.dev][Ly.idx] : Ly.khost,
                kv_staged_ ? dec_kv_out_v_[card.dev][Ly.idx] : Ly.vhost, Ly.where, yarn_fs_, yarn_low_, yarn_high_},
               card.nq + card.nkv, W, 1, shape_.att_key);
      // The indexer, split by position: each card scores its own blocks and sends its best; both merge the same.
      L.launch(q4("idx_prep"),
               {card.idxq, Ly.iqn, Ly.raw, card.ptab, npp_, plan, rope_, c, C, yarn_fs_, yarn_low_, yarn_high_},
               shape_.idx_h + 1, W, 1, shape_.idx_d);
      L.together(false);
      L.launch(q4("idx_pool"),
               {Ly.raw, card.ptab, npp_, Ly.ikn, Ly.pooled, plan, rope_, c, C, yarn_fs_, yarn_low_, yarn_high_}, W, 1, 1,
               shape_.idx_d);
      uint32_t nbl = (opt_.max_ctx / shape_.idx_block + C - 1) / C;
      L.launch(q4("idx_score"), {card.idxq, Ly.pooled, card.ptab, npp_, nbl, plan, card.scores, c, C},
               (nbl + 63) / 64, W, 1, 64);
      const size_t pitch = (size_t)STEP_MAX_ROWS * shape_.idx_cand();
      const auto cand = group.staged(card.icand, icand_, Ly.idx * page_classes_ * pitch, pitch,
                                     C > 1 ? (*events_)[idx_ev(Ly.idx, c)] : nullptr, true);
      L.launch(q4("idx_cand"), {card.scores, nbl, plan, card.blocks, card.bscores, cand.output, c, C}, W, 1, 1, 1024);
      cand.publish(L, (size_t)W * shape_.idx_cand());
      if (C > 1) L.wait({(*events_)[idx_ev(Ly.idx, 1 - c)]});
      const uint32_t rows_apart_c = STEP_MAX_ROWS;
      if (layout.merge_scores)
        L.launch(q4("idx_merge"), {cand.rows, C, rows_apart_c, plan, card.merged, card.blocks, card.bscores,
                                   card.cells, card.ncells}, W, 1, 1, 1024);
      else
        L.launch(q4("idx_merge"), {cand.rows, C, rows_apart_c, plan, card.merged, card.blocks, card.cells,
                                   card.ncells}, W, 1, 1, 1024);
      if (kv_res_ && kvs) {  // streamed: every page the rows read gets a resident copy before the attention reads it
        if (kv_staged_) {
          L.launch(q4("kvs_claim_staged"),
                   {card.ptab, npp_, kv_pages_, card.cells, card.ncells, plan, Ly.where, Ly.spage, Ly.ref, Ly.mark,
                    Ly.kst, kKvsAhead, Ly.miss, kvs_max_miss(shape_), kvs_req_[card.dev] + (size_t)Ly.idx * kvs_req_stride_,
                    stuck_ + 1 + dev},
                   1, 1, 1, 1024);
          if (host_poll_) {
            L.launch(q4("kvs_wait_staged"),
                     {Ly.kst, kvs_max_miss(shape_), kvs_ans_[card.dev] + (size_t)16 * Ly.idx, plan, stuck_},
                     1, 1, 1, 1);
          } else {
            if (mi >= parts.size() || !parts[mi].kv || parts[mi].layer != l)
              throw std::logic_error("missing KV decode event");
            L.signal((*miss_events_)[parts[mi].ready + c]);
            L.wait({(*miss_events_)[parts[mi].done]});
            mi++;
          }
          L.launch(q4("kvs_gather_staged"),
                   {kvs_stage_k_[card.dev], kvs_stage_v_[card.dev], Ly.kc, Ly.vc, card.nkv, Ly.kst, Ly.miss,
                    kvs_max_miss(shape_)},
                   1024, 1, 1, 64);
        } else {
          L.launch(q4("kvs_claim"), {card.ptab, npp_, kv_pages_, card.cells, card.ncells, plan, Ly.where, Ly.spage,
                                     Ly.ref, Ly.mark, Ly.kst, kKvsAhead, Ly.miss, kvs_max_miss(shape_), stuck_ + 1 + dev}, 1, 1, 1, 1024);
          L.launch(q4("kvs_gather"), {Ly.khost, Ly.vhost, Ly.kc, Ly.vc, card.nkv, Ly.kst, Ly.miss, kvs_max_miss(shape_)},
                   1024, 1, 1, 64);
        }
      }
      L.launch(q4("attn_split"), {card.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, card.cells, card.ncells,
                                  plan, card.att, Ly.where}, card.nkv, W, shape_.att_splits(), shape_.att_key);
      L.launch(q4("attn_merge"), {card.Q, card.nq, card.ncells, plan, card.att, card.o, card.oa8}, card.nq, W, 1,
               shape_.att_key);
      out_product(Ly.o, p1);
    }
    exchange(p1.rows, l, 0, card.inj[0] + shape_.hc_lr, Ly.hc_norm[1]);

    // The MoE block. The router's chain (the router, then the routed experts) and the shared expert's run side by
    // side, a step of each at a time.
    hc_mix(Ly.hc_norm[1], Ly.hc_down[1], Ly.hc_up[1], card.inj[1], true);
    auto *jobs = c == 0 ? static_cast<uint8_t *>(jobs_) + l * job_layer_bytes_ : nullptr;
    uint32_t *nmiss = card.nmiss + l * STEP_MAX_ROWS;
    L.together(true);
    bf16mv(Ly.router, shape_.experts + 1, shape_.embd, card.xbf16, card.rl);
    matvec(L, card, Ly.sh_gate, card.xa8, card.shg, W, nrows);
    matvec(L, card, Ly.sh_up, card.xa8, card.shu, W, nrows);
    L.together(false);
    // With cached experts, the router also groups them (router_group), so an expert several rows need is decoded
    // once for all of them.
    L.together(true);
    if (!Ly.cache)
      L.launch(q4("router"), {card.rl, Ly.slot_map, card.x, card.ids, card.w, card.slots, nmiss, jobs, plan,
                              shape_.experts}, W, 1, 1, lib_->arch(dev).vector_sg);
    else
      L.launch(q4("router_group"), {card.rl, Ly.slot_map, card.x, card.ids, card.w, card.slots, nmiss, jobs, plan,
                                    card.groups, card.ngroups, shape_.experts}, 1, 1, 1, group_wg(W));
    L.launch(q4("swiglu_a8"), {card.shg, card.shu, card.ff, plan, card.sha8}, (card.ff / 32 + 3) / 4, W, 1, 64);
    L.together(false);
    const bool host_miss = mi < parts.size() && parts[mi].layer == l && !parts[mi].kv;
    if (host_miss && c == 0) L.signal((*miss_events_)[parts[mi].ready]);
    if (Ly.cache) {
      const uint32_t A = moe_group_rows(W);
      const auto gu = kernel_layout::select_moe_decode(lib_->arch(dev), Ly.gu_type, A, false);
      const auto dn = kernel_layout::select_moe_decode(lib_->arch(dev), Ly.down_type, A, true);
      uint32_t gbpr = shape_.embd / quant_block_values(Ly.gu_type);
      uint32_t K = shape_.embd, xs = (uint32_t)a8_bytes(shape_.embd), per = shape_.used;
      L.together(true);
      // moe.cl's also writes h as a8.
      if (gu.module.empty())
        L.launch(kernel(dev, mv_module(Ly.gu_type, 16), "moe_gate_up_g"),
                 {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, card.ff, gbpr, Ly.up_off, card.xa8, K, xs, per,
                  card.h, card.grids},
                 (card.ff + gu.rows_per_wg - 1) / gu.rows_per_wg, W * shape_.used, 1, gu.local_x);
      else
        L.launch(kernel(dev, gu.module, "moe_gate_up_g"),
                 {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, card.ff, gbpr, Ly.up_off, card.xa8, K, xs, per,
                  card.h, card.grids, card.ha8},
                 (card.ff + gu.rows_per_wg - 1) / gu.rows_per_wg, W * shape_.used, 1, gu.local_x);
      matvec(L, card, Ly.sh_down, card.sha8, card.s, W, nrows);
      L.together(false);
      if (gu.module.empty()) quant(card.h, card.ff, W * shape_.used, card.ha8);
      uint32_t dbpr = card.ff / quant_block_values(Ly.down_type);
      uint32_t stride = (uint32_t)a8_bytes(card.ff);
      L.launch(kernel(dev, dn.module.empty() ? mv_module(Ly.down_type, 4) : dn.module, "moe_down_g"),
               {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, shape_.embd, dbpr, Ly.down_off, card.ha8, card.ff,
                stride, card.y, card.grids},
               (shape_.embd + dn.rows_per_wg - 1) / dn.rows_per_wg, W * shape_.used, 1, dn.local_x);
    } else {
      matvec(L, card, Ly.sh_down, card.sha8, card.s, W, nrows);
    }
    if (host_miss) {
      if (c == 0) L.wait({(*miss_events_)[parts[mi].done]});
      mi++;
    } else if (c == 0) {
      L.launch(q4("cpu_wait"), {nmiss, ans_seq_ + 16 * l, plan, stuck_}, 1, 1, 1, 1);
    }
    const auto p2 = product(l, 1);
    const float *cpu = c == 0 ? cpu_y_ + (size_t)l * STEP_MAX_ROWS * shape_.embd : nullptr;
    L.launch(q4("moe_combine"), {card.y, card.w, card.slots, card.s, card.rl, cpu, nmiss, plan, p2.output, shape_.experts},
             shape_.embd / 64, W, 1, 64, 1, 1, p2.signal());
    p2.publish(L, (size_t)W * shape_.embd);
    // The next layer's first norm with this combine, but before layer 1 (PLE) or a group boundary.
    normed = l + 1 < card.l1 && l + 1 != 1;
    exchange(p2.rows, l, C, card.inj[1] + shape_.hc_lr,
             normed ? card.layers[l + 1].hc_norm[0] : nullptr);
    if (df_on_ && dfc_.feature == shared::DfFeature::layer_mean) tap(l, card.R);
  }
  if (!card.last()) {
    const uint32_t next_g = card.g + 1, dw = group_width(next_g);
    const size_t bytes = (size_t)W * shape_.hc_dim() * 4;
    if (direct_handoff(card.g)) {
      for (uint32_t r = 0; r < dw; r++)
        if ((r < C ? r : 0) == c) {
          Card &dst = group_card(next_g, r);
          L.copy(dst.R, card.R, bytes, (*events_)[handoff_ev(dst.dev)]);
        }
    } else if (c == 0) {
      L.copy(handoff_host_ + (size_t)card.g * STEP_MAX_ROWS * shape_.hc_dim(), card.R, bytes,
             (*events_)[handoff_ev(groups_[next_g].devs[0])]);
    }
  } else if (head) {
    record_head(L, card, plan, W);
  }
  if (mi != parts.size()) throw std::logic_error("unused host decode event");
  L.close();
  card.lists[key] = std::move(list);
}

// A window's commit (CommitPlan): the accepted rows' recurrent state, replayed from what the window kept.
void Runtime::record_commit(Card &card, const DecodeLayout &layout) {
  card.commit = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *card.commit;
  auto q4 = [&](const char *name) { return kernel(card.dev, layer_module_, name); };
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &Ly = card.layers[l];
    if (Ly.attn) continue;
    L.launch(q4("gdn_conv_commit"), {Ly.wm, Ly.conv_state, Ly.conv_stride, card.nch, cplan_}, (card.nch + 63) / 64, 1, 1,
             64);
    L.launch(q4("gdn_commit"), {Ly.wu, card.nch, Ly.wgb, Ly.S, Ly.S_stride, card.nkh, card.nvh, cplan_}, card.nvh, 1,
             layout.gdn_tiles, shape_.gdn_d / layout.gdn_tiles * layout.gdn_parts);
  }
  if (card.holds(1))
    L.launch(q4("ple_commit"), {card.N, card.ple_hist, card.ple_stride, cplan_}, shape_.hc_dim() / 64, 1, 1, 64);
  L.close();
}

}  // namespace engine::qwen_family
