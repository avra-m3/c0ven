// Cross-family DFlash 2 block-plan builder, candidate merger and pass submitter (ADR-0050, ADR-0107).
// Any target model supplies only its embedding lookup, recorded context/block lists and optional vocab map.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>

#include "models/shared/dflash_drafter.h"
#include "models/shared/dflash_loader.h"

namespace engine::shared {

inline uint32_t df_pow2_width(uint32_t n) {
  uint32_t w = 1;
  while (w < n) w *= 2;
  return w;
}

inline uint32_t df_block_key(uint32_t width, uint32_t head_width) { return width * 16 + head_width; }

// Validate DFlash blocks (non-empty, unique in-bounds slots, <= STEP_MAX_RUN each, <= STEP_MAX_ROWS total).
// Returns total block rows `nb`.
uint32_t df_validate_blocks(std::span<const DfBlock> blocks, uint32_t slots);

// Populate `bplan` for `blocks` and invoke `fill_embed(row, token)` for every anchor and mask row.
void df_build_block_plan(DraftPlan &bplan, std::span<const DfBlock> blocks, std::span<const uint32_t> first,
                         uint32_t window, int32_t mask_token, bool causal,
                         const std::function<void(uint32_t row, int32_t token)> &fill_embed);

// Merge per-card top-k candidate buffers into `DfCandidates`, sorted by descending logit (tie-break by token).
// `map_token` optionally maps draft-head vocabulary indices back to target token IDs (identity if empty).
DfCandidates df_merge_candidates(std::span<const DfBlock> blocks, uint32_t cards, uint32_t max_candidates,
                                 const uint32_t *top_idx, const float *top_val, const uint32_t *top_n,
                                 const std::function<int32_t(uint32_t)> &map_token = {});

// Populate a direct context plan from `ctx[0..nctx)` (used by offline/direct df_pass).
void df_fill_context_plan(DraftPlan &cplan, const StepIn *ctx, uint32_t nctx, uint32_t slots);

// Load and shard DFlash 2 BF16 weights, norm weights, K/V ring buffers and scratch buffers onto one card.
// `CardDf` holds the standard DFlash card fields (nq, nkv, ff, fc, hnorm, norm, layers[l].{in_norm,post_norm,qn,kn,
// qkv,o,gu,down,abase,akp,mbase,mkp,rk,rv}, feat, ctx, ctxb, h, x, xb, xc, xcb, dyn, qkv, q, part, o, ob, gu, gub,
// hn, cplan, bplan). `upload(ptr, bytes)` allocates and optionally copies to device memory.
template <class RingT, class CardDf, class Upload>
void df_load_card(CardDf &D, const DflashFile &file, const DflashShape &s, uint32_t c, uint32_t C, uint32_t feat_dim,
                  uint32_t kp_dim, uint32_t ring_len, uint32_t slots, size_t part_floats, Upload &&upload) {
  if (s.heads % C || s.kv_heads % C || s.ff % C)
    throw std::runtime_error("DFlash 2 does not split over these cards");
  const uint32_t E = s.embd;
  D.nq = s.heads / C;
  D.nkv = s.kv_heads / C;
  D.ff = s.ff / C;
  auto dev16 = [&](const std::vector<uint16_t> &v) {
    return static_cast<uint16_t *>(upload(v.data(), v.size() * sizeof(uint16_t)));
  };
  auto devf = [&](const std::vector<uint16_t> &h) {
    const std::vector<float> f = bf16_to_f32(h);
    return static_cast<float *>(upload(f.data(), f.size() * sizeof(float)));
  };
  const size_t qd = (size_t)D.nq * s.head_dim, kd = (size_t)D.nkv * s.head_dim;
  D.fc = dev16(file.tensor("fc.weight", (size_t)E * feat_dim));
  D.hnorm = devf(file.tensor("hidden_norm.weight", E));
  D.norm = devf(file.tensor("norm.weight", E));
  for (uint32_t l = 0; l < s.layers; l++) {
    auto &Ly = D.layers[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    Ly.in_norm = devf(file.tensor(p + "input_layernorm.weight", E));
    Ly.post_norm = devf(file.tensor(p + "post_attention_layernorm.weight", E));
    Ly.qn = devf(file.tensor(p + "self_attn.q_norm.weight", s.head_dim));
    Ly.kn = devf(file.tensor(p + "self_attn.k_norm.weight", s.head_dim));
    Ly.qkv = dev16(concat_bf16(
        {slice_rows(file.tensor(p + "self_attn.q_proj.weight", (size_t)s.heads * s.head_dim * E), E, c * qd, qd),
         slice_rows(file.tensor(p + "self_attn.k_proj.weight", (size_t)s.kv_heads * s.head_dim * E), E, c * kd, kd),
         slice_rows(file.tensor(p + "self_attn.v_proj.weight", (size_t)s.kv_heads * s.head_dim * E), E, c * kd, kd)}));
    Ly.o = dev16(slice_cols(file.tensor(p + "self_attn.o_proj.weight", (size_t)E * s.heads * s.head_dim), E,
                            (size_t)s.heads * s.head_dim, c * qd, qd));
    Ly.gu = dev16(concat_bf16(
        {slice_rows(file.tensor(p + "mlp.gate_proj.weight", (size_t)s.ff * E), E, (size_t)c * D.ff, D.ff),
         slice_rows(file.tensor(p + "mlp.up_proj.weight", (size_t)s.ff * E), E, (size_t)c * D.ff, D.ff)}));
    Ly.down = dev16(slice_cols(file.tensor(p + "mlp.down_proj.weight", (size_t)E * s.ff), E, s.ff, (size_t)c * D.ff, D.ff));
    Ly.abase = devf(file.tensor(p + "attention_conv.base_kernel", 4 * E));
    Ly.akp = dev16(file.tensor(p + "attention_conv.kernel_projection.weight", (size_t)kp_dim * E));
    Ly.mbase = devf(file.tensor(p + "mlp_conv.base_kernel", 4 * E));
    Ly.mkp = dev16(file.tensor(p + "mlp_conv.kernel_projection.weight", (size_t)kp_dim * E));
    const size_t ring = (size_t)slots * ring_len * kd * sizeof(RingT);
    Ly.rk = static_cast<RingT *>(upload(nullptr, ring));
    Ly.rv = static_cast<RingT *>(upload(nullptr, ring));
  }
  constexpr size_t W = STEP_MAX_ROWS;
  auto fbuf = [&](size_t n) { return static_cast<float *>(upload(nullptr, W * n * sizeof(float))); };
  // Zeroed once: mv_xmx_bf16 reads whole tiles of 8 rows, also past a pass's active rows.
  auto bbuf = [&](size_t n) {
    std::vector<uint16_t> z(W * n, 0);
    return static_cast<uint16_t *>(upload(z.data(), z.size() * sizeof(uint16_t)));
  };
  D.feat = bbuf(feat_dim);
  D.ctx = fbuf(E);
  D.ctxb = bbuf(E);
  D.h = fbuf(E);
  D.x = fbuf(E);
  D.xb = bbuf(E);
  D.xc = fbuf(E);
  D.xcb = bbuf(E);
  D.dyn = fbuf(kp_dim);
  D.qkv = fbuf(qd + 2 * kd);
  D.q = fbuf(qd);
  D.part = fbuf(part_floats);
  D.o = fbuf(qd);
  D.ob = bbuf(qd);
  D.gu = fbuf(2 * D.ff);
  D.gub = bbuf(D.ff);
  D.hn = fbuf(E);
  D.cplan = static_cast<DraftPlan *>(upload(nullptr, sizeof(DraftPlan)));
  D.bplan = static_cast<DraftPlan *>(upload(nullptr, sizeof(DraftPlan)));
}

// End-to-end cross-family DFlash pass submission: validate blocks, build plan + embeddings, prepare events,
// execute context/block lists across cards and merge candidates.
template <class PrepareEvents, class ContextList, class BlockList>
DfCandidates df_submit_pass(uint32_t cards, uint32_t slots, uint32_t window, int32_t mask_token, bool causal,
                            std::span<const uint32_t> first, uint32_t nctx, DraftPlan &bplan,
                            std::span<const DfBlock> blocks, uint32_t max_candidates, const uint32_t *top_idx,
                            const float *top_val, const uint32_t *top_n,
                            const std::function<void(uint32_t row, int32_t token)> &fill_embed,
                            PrepareEvents &&prepare_events, ContextList &&ctx_list, BlockList &&block_list,
                            const std::function<int32_t(uint32_t)> &map_token = {}) {
  const uint32_t nb = df_validate_blocks(blocks, slots);
  if (nb) df_build_block_plan(bplan, blocks, first, window, mask_token, causal, fill_embed);
  prepare_events(nctx == 0);
  const uint32_t ctx_w = df_pow2_width(nctx);
  const uint32_t blk_key = nb ? df_block_key(df_pow2_width(nb), df_pow2_width(std::max<uint32_t>(nb - (uint32_t)blocks.size(), 1u))) : 0;
  df_execute(
      cards, nctx, nb, [&](uint32_t c) -> auto & { return ctx_list(c, ctx_w); },
      [&](uint32_t c) -> auto & { return block_list(c, blk_key); });
  return df_merge_candidates(blocks, cards, max_candidates, top_idx, top_val, top_n, map_token);
}

}  // namespace engine::shared
