// Cross-family DFlash 2 block-plan builder, typed card buffers, candidate merger and pass submitter
// (ADR-0050, ADR-0107). Any target model supplies only its embedding lookup, recorded context/block lists and
// optional vocab map.
#pragma once

#include <algorithm>
#include <compare>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api/candidates.h"
#include "models/shared/dflash_drafter.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/draft_vocab.h"

namespace engine::shared {

inline uint32_t df_pow2_width(uint32_t n) {
  if (n > STEP_MAX_ROWS) throw std::invalid_argument("DFlash width exceeds STEP_MAX_ROWS");
  uint32_t w = 1;
  while (w < n) w *= 2;
  return w;
}

// Key for recorded block command lists: padded total block rows and padded head rows.
struct DflashBlockKey {
  uint32_t width = 0;
  uint32_t head_width = 0;
  auto operator<=>(const DflashBlockKey &) const = default;
};

struct ValidatedDfBlocks {
  std::span<const DfBlock> blocks;
  uint32_t total_rows = 0;
  uint32_t head_rows = 0;
};

struct DflashPassConfig {
  uint32_t cards = 0;
  uint32_t slots = 0;
  uint32_t window = 0;
  int32_t mask_token = 0;
  bool causal = false;
  std::span<const uint32_t> first;  // length == slots
};

struct DflashCandidateView {
  uint32_t cards = 0;
  uint32_t max_candidates = 0;
  const uint32_t *top_idx = nullptr;  // [cards][STEP_MAX_ROWS][max_candidates]
  const float *top_val = nullptr;     // [cards][STEP_MAX_ROWS][max_candidates]
  const uint32_t *top_n = nullptr;    // [cards][STEP_MAX_ROWS]
};

// Shared device buffer layout for DFlash 2 on one card, with FP16 K/V rings.
struct DflashCardBuffers {
  DraftVocab::Slice vocab{};
  uint32_t *token_ids = nullptr;

  template <class Upload>
  void load_vocab(const DraftVocab &map, uint32_t first, uint32_t rows, Upload upload) {
    vocab = map.slice(first, rows);
    if (!map.ids.empty() && vocab.count)
      token_ids = static_cast<uint32_t *>(upload(map.ids.data() + vocab.offset, vocab.count * sizeof(uint32_t)));
  }

  uint32_t nq = 0, nkv = 0, ff = 0;
  uint16_t *fc = nullptr;
  uint16_t *projection = nullptr;
  float *projected = nullptr;
  float *hnorm = nullptr, *norm = nullptr;
  struct Layer {
    float *in_norm = nullptr, *post_norm = nullptr, *qn = nullptr, *kn = nullptr;
    // qkv: q's rows, then k's and v's; gu: gate's, then up's.
    uint16_t *qkv = nullptr, *o = nullptr, *gu = nullptr, *down = nullptr;
    float *abase = nullptr, *mbase = nullptr;  // convolutions' fixed taps, [set][tap][embd]
    uint16_t *akp = nullptr, *mkp = nullptr;   // dynamic taps' projections, kp_dim rows
    uint16_t *rk = nullptr, *rv = nullptr;        // ring: [slot][ring_len][nkv][head_dim]
  };
  std::vector<Layer> layers;
  uint16_t *feat = nullptr;  // [STEP_MAX_ROWS][feat_dim]
  // Scratch buffers, STEP_MAX_ROWS rows; BF16 ones are zeroed so tile reads past active rows stay finite.
  float *ctx = nullptr, *h = nullptr, *x = nullptr, *xc = nullptr, *dyn = nullptr, *qkv = nullptr, *q = nullptr,
        *part = nullptr, *o = nullptr, *gu = nullptr, *hn = nullptr;
  uint16_t *ctxb = nullptr, *xb = nullptr, *xcb = nullptr, *ob = nullptr, *gub = nullptr;
  DraftPlan *cplan = nullptr, *bplan = nullptr;
};

struct DflashIdentityMap {
  int32_t operator()(uint32_t raw) const { return static_cast<int32_t>(raw); }
};

// Validate DFlash blocks (non-empty, unique in-bounds slots, <= STEP_MAX_RUN each, <= STEP_MAX_ROWS total).
ValidatedDfBlocks df_validate_blocks(std::span<const DfBlock> blocks, uint32_t slots);

// Populate `bplan` for validated `blocks` and invoke `fill_embed(row, token)` for every anchor and mask row.
template <class FillEmbed>
void df_build_block_plan(DraftPlan &bplan, const ValidatedDfBlocks &validated, const DflashPassConfig &cfg,
                         FillEmbed &&fill_embed) {
  if (cfg.first.size() != cfg.slots) throw std::invalid_argument("DFlash first span does not match slot count");
  uint32_t r = 0, h = 0;
  for (const DfBlock &bk : validated.blocks) {
    for (uint32_t j = 0; j < bk.n; j++, r++) {
      const uint32_t pos = bk.pos + j;
      uint32_t lo = std::max(cfg.first[bk.slot], pos + 1 > cfg.window ? pos + 1 - cfg.window : 0u);
      lo = std::min(lo, bk.pos);
      bplan.rows[r] = {bk.slot, pos, r - j, bk.n, lo, j == 0 ? DRAFT_NO_HEAD : h++, {0, 0}};
      fill_embed(r, j == 0 ? bk.token : cfg.mask_token);
    }
  }
  bplan.nrows = r;
  bplan.nhead = h;
  bplan.causal = cfg.causal ? 1u : 0u;
}

// Merge per-card top-k candidate buffers into `DfCandidates`, sorted by descending logit (tie-break by token).
// `map_token` maps draft-head vocabulary indices back to target token IDs.
template <class MapToken = DflashIdentityMap>
DfCandidates df_merge_candidates(const ValidatedDfBlocks &validated, const DflashCandidateView &cand,
                                 MapToken &&map_token = {}) {
  DfCandidates out(validated.blocks.size());
  if (validated.blocks.empty()) return out;
  if (!cand.top_idx || !cand.top_val || !cand.top_n)
    throw std::invalid_argument("DFlash candidate buffers are null");
  uint32_t r = 0;
  for (size_t b = 0; b < validated.blocks.size(); b++) {
    out[b].resize(validated.blocks[b].n - 1);
    for (uint32_t j = 1; j < validated.blocks[b].n; j++, r++) {
      auto &o = out[b][j - 1];
      for (uint32_t c = 0; c < cand.cards; c++) {
        const size_t base = ((size_t)c * STEP_MAX_ROWS + r) * cand.max_candidates;
        const uint32_t count = std::min(cand.top_n[c * STEP_MAX_ROWS + r], cand.max_candidates);
        for (uint32_t i = 0; i < count; i++) {
          const uint32_t raw = cand.top_idx[base + i];
          o.push_back({map_token(raw), cand.top_val[base + i]});
        }
      }
      merge_candidates(o, cand.max_candidates);
    }
  }
  return out;
}

// Populate a direct context plan from `ctx[0..nctx)` (used by offline/direct df_pass).
void df_fill_context_plan(DraftPlan &cplan, const StepIn *ctx, uint32_t nctx, uint32_t slots);

// For targets that capture the whole pass, gather confirmed rows only. DraftRow.row0 is the original source row.
// Runs have passed Drafter::advance checks. Project long contiguous tiles directly and leave up to STEP_MAX_ROWS
// rows in ctx for a combined context + block pass. flush consumes ctx synchronously.
template <class Prompt, class Flush>
void df_gather_context(DraftPlan &ctx, TargetRows view, std::span<const ConfirmedRun> runs, uint32_t capacity,
                       uint32_t tile, Prompt &&prompt, Flush &&flush) {
  if (tile <= STEP_MAX_ROWS) throw std::invalid_argument("DFlash prompt tile must exceed STEP_MAX_ROWS");
  ctx = {};
  for (const auto &run : runs) {
    if (run.row0 > capacity || run.n > capacity - run.row0)
      throw std::out_of_range("DFlash 2 context past the target pass");
    for (uint32_t i = 0; i < run.n;) {
      const uint32_t src = run.row0 + i;
      const StepIn &row = view.rows[src - view.first];
      if (view.source == RowSource::prompt && run.n - i > STEP_MAX_ROWS) {
        const uint32_t n = std::min(tile, run.n - i);
        prompt(src, n, row);
        i += n;
      } else {
        if (ctx.nrows == STEP_MAX_ROWS) {
          flush();
          ctx.nrows = 0;
        }
        ctx.rows[ctx.nrows++] = {row.slot, row.pos, src, 0, 0, DRAFT_NO_HEAD, {0, 0}};
        i++;
      }
    }
  }
}

// One pair of host codebooks serves all cards. Only rank zero projects the normalized head rows.
template <class Runtime>
DflashSelector df_load_selector(const std::string &dir, const DflashShape &s, uint32_t vocab, Runtime &rt) {
  if (!s.selector_rank) return {};
  if (s.target_vocab != vocab) throw std::runtime_error("DFlash 2 candidate selector vocabulary mismatch");
  const DflashFile file(dir, s);
  const size_t words = size_t(vocab) * s.selector_rank;
  return {s.selector_rank, s.selector_top_k, file.tensor("candidate_selector.predecessor_codebook", words),
          file.tensor("candidate_selector.successor_codebook", words),
          static_cast<float *>(rt.alloc_host(size_t(STEP_MAX_ROWS) * s.selector_rank * sizeof(float)))};
}

// Load and shard DFlash 2 BF16 weights, norm weights, K/V ring buffers and scratch buffers onto one card.
// Upload contract: `upload(src, bytes)` returns device-accessible memory owned by the caller with at least
// natural alignment for float/uint16_t/DraftPlan. If `src` is null, memory is left uninitialized. If `src`
// is non-null, its bytes must be copied or consumed synchronously before `upload` returns.
template <class Upload>
void df_load_card(DflashCardBuffers &D, const DflashFile &file, const DflashShape &s, uint32_t c,
                  uint32_t C, uint32_t slots, Upload &&upload) {
  s.validate();
  s.validate_cards(C);
  if (c >= C) throw std::runtime_error("DFlash 2 card rank out of range");
  if (!slots) throw std::runtime_error("DFlash 2 slot count out of range");
  D.layers.resize(s.layers);
  const uint32_t E = s.embd;
  const uint32_t feat_dim = s.feat_dim();
  const uint32_t kp_dim = s.kp_dim();
  const uint32_t conv_base = s.conv_base_elements();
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
  const uint64_t part_stride = uint64_t(D.nq) * (s.head_dim + 2);
  if (s.splits() > SIZE_MAX / (STEP_MAX_ROWS * sizeof(float)) / part_stride ||
      s.ring_len() > SIZE_MAX / (slots * sizeof(uint16_t)) / kd)
    throw std::runtime_error("DFlash 2 attention buffers exceed address space");
  const size_t part_floats = part_stride * s.splits();
  const size_t ring = (size_t)slots * s.ring_len() * kd * sizeof(uint16_t);
  if (!c && s.selector_rank)
    D.projection = dev16(file.tensor("candidate_selector.hidden_projection.weight", size_t(s.selector_rank) * E));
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
    Ly.down =
        dev16(slice_cols(file.tensor(p + "mlp.down_proj.weight", (size_t)E * s.ff), E, s.ff, (size_t)c * D.ff, D.ff));
    Ly.abase = devf(file.tensor(p + "attention_conv.base_kernel", conv_base));
    Ly.akp = dev16(file.tensor(p + "attention_conv.kernel_projection.weight", (size_t)kp_dim * E));
    Ly.mbase = devf(file.tensor(p + "mlp_conv.base_kernel", conv_base));
    Ly.mkp = dev16(file.tensor(p + "mlp_conv.kernel_projection.weight", (size_t)kp_dim * E));
    Ly.rk = static_cast<uint16_t *>(upload(nullptr, ring));
    Ly.rv = static_cast<uint16_t *>(upload(nullptr, ring));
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

// End-to-end cross-family DFlash pass submission: validate blocks, build plan + embeddings (skipped for context-only
// passes), prepare events, execute context/block lists across cards and merge candidates.
template <class FillEmbed, class PrepareEvents, class ContextList, class BlockList, class MapToken = DflashIdentityMap,
          class Cancel = std::nullptr_t>
DfCandidates df_submit_pass(const DflashPassConfig &cfg, uint32_t nctx, DraftPlan &bplan,
                            std::span<const DfBlock> blocks, const DflashCandidateView &cand, FillEmbed &&fill_embed,
                            PrepareEvents &&prepare_events, ContextList &&ctx_list, BlockList &&block_list,
                            MapToken &&map_token = {}, Cancel &&cancel = nullptr) {
  if (cfg.first.size() != cfg.slots) throw std::invalid_argument("DFlash first span does not match slot count");
  if (nctx > STEP_MAX_ROWS) throw std::invalid_argument("a context pass takes at most STEP_MAX_ROWS rows");
  if (cand.cards != cfg.cards) throw std::invalid_argument("DFlash candidate view card count mismatch");
  const ValidatedDfBlocks v = df_validate_blocks(blocks, cfg.slots);
  if (v.total_rows) df_build_block_plan(bplan, v, cfg, std::forward<FillEmbed>(fill_embed));
  prepare_events(nctx == 0);
  const uint32_t ctx_w = nctx ? df_pow2_width(nctx) : 0;
  const DflashBlockKey blk_key = v.total_rows ? DflashBlockKey{df_pow2_width(v.total_rows), df_pow2_width(v.head_rows)}
                                              : DflashBlockKey{};
  df_execute(
      cfg.cards, nctx, v.total_rows, [&](uint32_t c) -> auto & { return ctx_list(c, ctx_w); },
      [&](uint32_t c) -> auto & { return block_list(c, blk_key); }, std::forward<Cancel>(cancel));
  return df_merge_candidates(v, cand, std::forward<MapToken>(map_token));
}

}  // namespace engine::shared
