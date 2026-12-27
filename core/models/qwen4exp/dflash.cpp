// The DFlash 2 drafter (docs/MODEL_FILES.md, "The DFlash 2 drafter"; ADR-0050): five Qwen3-shaped layers that read
// the main model's hidden states at five layers and draft a block of positions in one pass. Split by heads and MLP
// rows as the draft layer is (docs/DESIGN.md, section 5), with two exchanges a layer; each slot keeps the drafter's K
// and V of its last DF_RING positions. Its BF16 weights and config are the files as published.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "models/qwen4exp/model_impl.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/dflash_runtime.h"
#include "models/shared/mxfp4_head.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

constexpr shared::DflashShape kDfShape{
    DF_LAYERS, DF_EMBD,   DF_H,   DF_KV,
    DF_D,      DF_FF,     DF_GROUP, DF_KP / 2 / (DF_EMBD / DF_GROUP),
    DF_WINDOW, DF_ROPE_BASE, STEP_MAX_RUN, DF_EPS,
};

}  // namespace

std::vector<uint16_t> read_df_tensor(const std::string &dir, const std::string &name, size_t elements) {
  return shared::read_dflash_tensor(dir, name, elements, kDfShape);
}

DfConfig read_df_config(const std::string &dir) {
  const shared::DflashConfig parsed = shared::read_dflash_config(dir, kDfShape);
  if (parsed.is_causal)
    throw std::runtime_error("qwen4exp DFlash 2 does not support causal draft blocks (is_causal: true)");
  DfConfig c{};
  c.mask_token = parsed.mask_token;
  for (uint32_t k = 0; k < DF_LAYERS; k++) c.targets[k] = parsed.target_layer_ids[k];
  return c;
}

bool is_dflash_dir(const std::string &dir) { return shared::is_dflash_dir(dir); }

void Model::init_dflash() {
  if (shape_.embd != DF_EMBD)
    throw std::runtime_error("DFlash 2 reads hidden states of " + std::to_string(DF_EMBD) +
                             " values; the model's are " + std::to_string(shape_.embd));
  dfc_ = read_df_config(opt_.draft_dir);
  df_vocab_ = shared::DraftVocab::read(opt_.draft_dir, shape_.vocab);
  for (uint32_t k = 0; k < DF_LAYERS; k++)
    if (dfc_.targets[k] >= shape_.layers)
      throw std::runtime_error("DFlash 2 reads layer " + std::to_string(dfc_.targets[k]) + "; the model has " +
                               std::to_string(shape_.layers));
  if ((uint32_t)dfc_.mask_token >= shape_.vocab)
    throw std::runtime_error("DFlash 2's mask token is outside the model's vocabulary");
  df_on_ = true;
  const uint32_t C = last_width();
  dfcplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  dfbplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  std::memset(dfcplan_, 0, sizeof(DraftPlan));
  std::memset(dfbplan_, 0, sizeof(DraftPlan));
  dfembed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * DF_EMBD * 4));
  dfex_ = static_cast<float *>(rt_->alloc_host((size_t)2 * DF_LAYERS * C * STEP_MAX_ROWS * DF_EMBD * 4));
  dtop_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)C * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_val_ = static_cast<float *>(rt_->alloc_host((size_t)C * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_n_ = static_cast<uint32_t *>(rt_->alloc_host(C * STEP_MAX_ROWS * 4));
  // The exchanges' events, then one a card in the last group: its context pass is done.
  devents_ = std::make_unique<ze::EventPool>(*rt_, (2 * DF_LAYERS + 1) * C);
  const size_t pf = (size_t)PROMPT_MAX_RUNS * STEP_MAX_RUN * DF_FEAT * 2;
  pfeat_ = static_cast<uint16_t *>(rt_->alloc_host(pf));
  std::memset(pfeat_, 0, pf);
  if (ngroups() > 1) {
    const size_t hf = (size_t)STEP_MAX_ROWS * DF_FEAT * 2;
    df_feat_host_ = static_cast<uint16_t *>(rt_->alloc_host(hf));
    std::memset(df_feat_host_, 0, hf);
  }
  dffirst_.assign(opt_.slots, 0);
}

void Model::load_dflash(Card &card) {
  card.df = std::make_unique<DfCard>();
  DfCard &D = *card.df;
  D.vocab = df_vocab_.slice(card.vocab0, card.vocab_n);
  if (!df_vocab_.ids.empty() && D.vocab.count)
    D.token_ids = upload<uint32_t>(card, df_vocab_.ids.data() + D.vocab.offset, D.vocab.count * sizeof(uint32_t));
  const shared::DflashFile file(opt_.draft_dir, kDfShape);
  constexpr size_t splits = (DF_WINDOW + STEP_MAX_RUN + 63) / 64;
  const size_t part_floats = (size_t)(DF_H / card.C) * splits * (DF_D + 2);
  if (shared::mxfp4_head::enabled_by_env() && df_vocab_.ids.empty() &&
      shared::mxfp4_head::compatible(card.vocab_n, card.head.K)) {
    const auto &ow = src("output.weight");
    const size_t rows = card.vocab_n, K = card.head.K;
    std::vector<float> tmp(rows * K);
    auto to_float = ggml_get_type_traits((ggml_type)ow.type)->to_float;
    const size_t bpr = ow.row_bytes();
    for (size_t r = 0; r < rows; ++r)
      to_float(ow.data + (card.vocab0 + r) * bpr, tmp.data() + r * K, int64_t(K));
    std::vector<uint8_t> packed(shared::mxfp4_head::packed_bytes(uint32_t(rows), uint32_t(K)));
    shared::mxfp4_head::quantize_f32(tmp.data(), uint32_t(rows), uint32_t(K), packed.data());
    D.mxfp4_head = upload<uint8_t>(card, packed.data(), packed.size());
  }
  shared::df_load_card<float, DF_LAYERS>(
      D, file, kDfShape, card.c, card.C, DF_RING, opt_.slots, part_floats,
      [&](const void *src, size_t bytes) -> void * { return upload<uint8_t>(card, src, bytes); });
}

// A context pass of W rows (the last decode step's features into each slot's ring) or, with block, a block pass of W
// rows whose head reads Wh of them (each block's rows after its first; the first's logits are the decode step's).
void Model::record_df(Card &card, uint32_t W, bool block, uint32_t Wh) {
  DfCard &D = *card.df;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, E = DF_EMBD;
  auto df = [&](const char *name) { return kernel(card.dev, "qwen4exp_dflash", name); };
  auto common = [&](const char *name) { return kernel(card.dev, rows_module("common", W), name); };
  const uint32_t zero = 0, nq = D.nq, nkv = D.nkv, qd = nq * DF_D, kd = nkv * DF_D;
  const float one = 1.0f;
  DraftPlan *pl = block ? D.bplan : D.cplan;
  const uint32_t *nrows = &pl->nrows;
  uint16_t *no_yb = nullptr;
  // The BF16 products on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), K split in 4, as the draft
  // layer's.
  auto bf16mv = [&](const uint16_t *Wt, uint32_t rows, uint32_t K, const uint16_t *xb, float *y,
                    ze_event_handle_t signal = nullptr) {
    if (opt_.trace) L.label("mv_xmx_bf16 " + std::to_string(rows) + "x" + std::to_string(K));
    L.launch(common("mv_xmx_bf16"), {Wt, rows, K, K, xb, nrows, y, rows, zero, one, rows, 4u, no_yb},
             (rows + 15) / 16, 1, 1, 16 * 4, 1, 1, signal);
  };
  L.copy(pl, block ? dfbplan_ : dfcplan_, sizeof(DraftPlan));
  if (!block) {
    // The context: fc and its norm, then each layer's keys and values of it (the layers' inputs never see it).
    bf16mv(D.fc, E, DF_FEAT, D.feat, D.ctx);
    float *no_out = nullptr;
    L.launch(df("df_norm"), {D.ctx, D.hnorm, pl, no_out, D.ctxb}, W, 1, 1, 256);
    const float *no_q = nullptr;
    float *no_qout = nullptr;
    const uint32_t kvd = 2 * kd;
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
      DfCard::Layer &Ly = D.layers[l];
      bf16mv(Ly.qkv + (size_t)qd * E, kvd, E, D.ctxb, D.qkv);  // k and v
      L.launch(df("df_prep"), {no_q, D.qkv, D.qkv + kd, kvd, no_qout, Ly.qn, Ly.kn, zero, nkv, Ly.rk, Ly.rv, pl}, nkv,
               W, 1, DF_D);
    }
    L.signal((*devents_)[2 * DF_LAYERS * C + c]);
    L.close();
    D.ctx_lists[W] = std::move(list);
    return;
  }
  const shared::DflashBlockKey key{W, Wh};
  if (opt_.trace) {
    D.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(8192 * 8));
    L.trace(D.trace[key], 8192);
  }
  L.wait({(*devents_)[2 * DF_LAYERS * C + c]});  // the ring holds the context's keys and values
  L.copy(D.h, dfembed_, (size_t)W * E * 4);
  // Exchange x, as the draft layer's: each card's product writes its partial sums into its block of dfex_ in host
  // memory and signals; each card waits for the other's, then adds both. With peer access, from 2 rows, as the decode
  // step's: the product writes into the card's block of xp (two exchanges' worth, used in turn), which is copied to
  // the same block of the other card's.
  uint32_t x = 0;
  const bool peer = C > 1 && card.p2p && W > 1;
  auto partial = [&](uint32_t ex, uint32_t from) {
    if (peer) return card.xp + ((size_t)(ex % 2) * C + from) * STEP_MAX_ROWS * E;
    return dfex_ + ((size_t)ex * C + from) * STEP_MAX_ROWS * E;
  };
  auto event = [&]() { return C > 1 && !peer ? (*devents_)[x * C + c] : nullptr; };
  auto send = [&]() {
    if (!peer) return;
    float *to = group_card(card.g, 1 - c).xp + ((size_t)(x % 2) * C + c) * STEP_MAX_ROWS * E;
    L.copy(to, partial(x, c), (size_t)W * E * 4, (*devents_)[x * C + c]);
  };
  auto exchange = [&](const float *base) {
    send();
    if (C > 1) L.wait({(*devents_)[x * C + (1 - c)]});
    L.launch(df("df_finish"), {partial(x, 0), C, D.dyn, base, pl, D.h}, E / 64, W, 1, 64);
    x++;
  };
  constexpr uint32_t splits = (DF_WINDOW + STEP_MAX_RUN + 63) / 64;
  const uint32_t qkvd = qd + 2 * kd;
  for (uint32_t l = 0; l < DF_LAYERS; l++) {
    DfCard::Layer &Ly = D.layers[l];
    // Attention: the norm, the convolution before it, q k v, the queries and keys normed and turned, the block's
    // keys and values into the ring, attention over the ring, o; then the convolution after it.
    L.launch(df("df_norm"), {D.h, Ly.in_norm, pl, D.x, D.xb}, W, 1, 1, 256);
    bf16mv(Ly.akp, DF_KP, E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.abase, pl, D.xc, D.xcb}, E / 64, W, 1, 64);
    bf16mv(Ly.qkv, qkvd, E, D.xcb, D.qkv);
    L.launch(df("df_prep"), {D.qkv, D.qkv + qd, D.qkv + qd + kd, qkvd, D.q, Ly.qn, Ly.kn, nq, nkv, Ly.rk, Ly.rv, pl},
             nq + nkv, W, 1, DF_D);
    L.launch(df("df_attn"), {D.q, Ly.rk, Ly.rv, nq, nkv, pl, D.part}, nkv, W, splits, DF_D);
    L.launch(df("df_merge"), {nq, pl, D.part, D.o, D.ob}, nq, W, 1, DF_D);
    bf16mv(Ly.o, E, qd, D.ob, partial(x, c), event());
    exchange(Ly.abase);
    // The MLP, between its own convolutions.
    L.launch(df("df_norm"), {D.h, Ly.post_norm, pl, D.x, D.xb}, W, 1, 1, 256);
    bf16mv(Ly.mkp, DF_KP, E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.mbase, pl, D.xc, D.xcb}, E / 64, W, 1, 64);
    bf16mv(Ly.gu, 2 * D.ff, E, D.xcb, D.gu);
    L.launch(df("df_swiglu"), {D.gu, D.ff, pl, D.gub}, (D.ff + 63) / 64, W, 1, 64);
    bf16mv(Ly.down, E, D.ff, D.gub, partial(x, c), event());
    exchange(Ly.mbase);
  }
  // The final norm of the rows the head reads, packed from row 0; then the main model's head and their largest logits.
  const uint32_t *nhead = &pl->nhead;
  auto head = [&](const char *name) { return kernel(card.dev, rows_module("common", Wh), name); };
  L.launch(df("df_norm_head"), {D.h, D.norm, pl, D.hn}, W, 1, 1, 256);
  const uint32_t units = E / 32 * Wh, gs = E;
  L.launch(head("quantize_a8"), {D.hn, gs, gs, Wh, card.xa8}, (units + 3) / 4, 1, 1, 64);
  if (df_vocab_.ids.empty() && D.mxfp4_head) {
    shared::mxfp4_head::launch_a8(L, *lib_, card.dev, D.mxfp4_head, card.vocab_n, E, card.xa8, Wh, card.logits);
  } else if (df_vocab_.ids.empty()) {
    matvec(L, card, card.head, card.xa8, card.logits, Wh, nhead);
  } else if (D.vocab.count) {
    const auto &m = card.head;
    const uint32_t lanes = model_ops::lanes_for(m.type, m.K), group = 4 * (lib_->arch(card.dev).vector_sg / lanes);
    L.launch(kernel(card.dev, mv_module(m.type, lanes, Wh), "matvec_indexed"),
             {m.p, m.rows, m.bpr, card.xa8, m.K, (uint32_t)a8_bytes(m.K), nhead, card.logits, card.vocab_n,
              card.grids, D.token_ids, card.vocab0, D.vocab.count},
             (D.vocab.count + group - 1) / group, 1, 1, 64);
  }
  uint32_t *ti = dtop_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  float *tv = dtop_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  L.launch(head("topk_rows"), {card.logits, card.vocab_n, D.vocab.count, opt_.candidates, D.vocab.offset, nhead, ti, tv,
                               dtop_n_ + (size_t)c * STEP_MAX_ROWS},
           Wh, 1, 1, 1024);
  L.close();
  D.block_lists[key] = std::move(list);
}

DfCandidates Model::df_pass(const StepIn *ctx, uint32_t nctx, const DfBlock *blocks, uint32_t nblocks) {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  shared::df_fill_context_plan(*dfcplan_, ctx, nctx, opt_.slots);
  return df_submit(blocks, nblocks);
}

DfCandidates Model::df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                 std::span<const DfBlock> blocks) {
  std::array<shared::DfUpload, PROMPT_MAX_RUNS> uploads;
  const uint32_t n = shared::df_context_plan(*dfcplan_, view, runs, *plan_, pplan_, uploads);
  for (uint32_t i = 0; i < n; i++) {
    const auto [src, dst, count] = uploads[i];
    for (auto &card : cards_)
      if (card->df)
        card->up->copy(card->df->feat + (size_t)dst * DF_FEAT, pfeat_ + (size_t)src * DF_FEAT,
                       (size_t)count * DF_FEAT * 2);
  }
  if (n)
    for (auto &card : cards_)
      if (card->df) card->up->synchronize();
  return df_submit(blocks.data(), (uint32_t)blocks.size());
}

DfCandidates Model::df_submit(const DfBlock *blocks, uint32_t nblocks) {
  const uint32_t lg = ngroups() - 1, C = last_width();
  const auto span = std::span(blocks, nblocks);
  const GgufTensor &te = token_embedding_;
  const auto to_float = nblocks ? ggml_get_type_traits((ggml_type)te.type)->to_float : nullptr;
  const shared::DflashPassConfig cfg{C, opt_.slots, DF_WINDOW, dfc_.mask_token, false, dffirst_};
  const shared::DflashCandidateView cand{C, opt_.candidates, dtop_idx_, dtop_val_, dtop_n_};
  if (nblocks) {
    const auto v = shared::df_validate_blocks(span, opt_.slots);
    const shared::DflashBlockKey key{shared::df_pow2_width(v.total_rows), shared::df_pow2_width(v.head_rows)};
    for (uint32_t c = 0; c < C; c++) group_card(lg, c).df->last = key;
  }
  return shared::df_submit_pass(
      cfg, dfcplan_->nrows, *dfbplan_, span, cand,
      [&](uint32_t r, int32_t tok) {
        to_float(te.data + (uint64_t)tok * te.row_bytes(), dfembed_ + (size_t)r * DF_EMBD, DF_EMBD);
      },
      [&](bool empty_ctx) {
        for (uint32_t i = 0; i < devents_->size(); i++) ZE_CHECK(zeEventHostReset((*devents_)[i]));
        if (empty_ctx)
          for (uint32_t c = 0; c < C; c++) ZE_CHECK(zeEventHostSignal((*devents_)[2 * DF_LAYERS * C + c]));
      },
      [&](uint32_t c, uint32_t ctx_width) -> ze::List & { return *group_card(lg, c).df->ctx_lists.at(ctx_width); },
      [&](uint32_t c, shared::DflashBlockKey key) -> ze::List & {
        return *group_card(lg, c).df->block_lists.at(key);
      },
      [&](uint32_t raw) { return (int32_t)df_vocab_.token(raw); });
}

void Model::df_context_prompt(const StepIn *rows, uint32_t n, uint32_t end) {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  if (n == 0 || n > STEP_MAX_RUN) throw std::runtime_error("a prompt context takes 1 to STEP_MAX_RUN rows");
  // The run that ends at row end: p_df_feat kept its last rows' features.
  for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
    const PromptPlan &pp = pplan_[1 + r];
    if (pp.n == 0 || pp.row0 + pp.n != end) continue;
    // Only the run's rows in its last chunk have features: a shorter run gives fewer context rows.
    const uint32_t m = std::min<uint32_t>(pp.n, STEP_MAX_RUN);
    if (n > m) {
      rows += n - m;
      n = m;
    }
    const uint16_t *src = pfeat_ + ((size_t)r * STEP_MAX_RUN + m - n) * DF_FEAT;
    for (auto &card : cards_)
      if (card->df) card->up->copy(card->df->feat, src, (size_t)n * DF_FEAT * 2);
    for (auto &card : cards_)
      if (card->df) card->up->synchronize();
    df_pass(rows, n, nullptr, 0);
    return;
  }
  throw std::runtime_error("no prompt run ends at that row");
}

void Model::df_start(uint32_t slot, uint32_t first) {
  if (!df_on_ || slot >= opt_.slots) throw std::runtime_error("no such DFlash 2 slot");
  dffirst_[slot] = first;
}

bool Model::df_on_card(uint32_t c) const { return df_on_ && cards_.at(c)->df; }

std::vector<TraceRow> Model::df_trace(uint32_t c) const {
  const DfCard *D = df_on_ ? cards_.at(c)->df.get() : nullptr;
  if (!D || !D->last.width || !D->trace.count(D->last)) return {};
  return trace_rows(*D->block_lists.at(D->last), D->trace.at(D->last), rt_->cards()[c]);
}

std::vector<uint16_t> Model::df_features(uint32_t row) {
  if (!df_on_ || row >= STEP_MAX_ROWS) throw std::runtime_error("no such DFlash 2 features");
  std::vector<uint16_t> v(DF_FEAT);
  Card &card = group_card(ngroups() - 1, 0);
  card.up->copy(v.data(), card.df->feat + (size_t)row * DF_FEAT, DF_FEAT * 2);
  card.up->synchronize();
  return v;
}

std::vector<float> Model::df_hidden() {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  std::vector<float> v((size_t)STEP_MAX_ROWS * DF_EMBD);
  Card &card = group_card(ngroups() - 1, 0);
  card.up->copy(v.data(), card.df->hn, v.size() * 4);
  card.up->synchronize();
  return v;
}

}  // namespace engine::qwen4exp
