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
#include "models/qwen4/model_impl.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/dflash_record.h"

namespace engine::qwen4 {

using namespace detail;

namespace {

constexpr shared::DflashShape kDfShape{
    DF_LAYERS, DF_EMBD, DF_H, DF_KV, DF_D, DF_FF, DF_GROUP, 2, DF_WINDOW, DF_ROPE_BASE, STEP_MAX_RUN, DF_EPS,
};

}  // namespace

std::vector<uint16_t> read_df_tensor(const std::string &dir, const std::string &name, size_t elements) {
  return shared::read_dflash_tensor(dir, name, elements, kDfShape);
}

DfConfig read_df_config(const std::string &dir) {
  const shared::DflashConfig parsed = shared::read_dflash_config(dir, kDfShape);
  DfConfig c{};
  c.embd = parsed.shape.embd;
  c.heads = parsed.shape.heads;
  c.kv_heads = parsed.shape.kv_heads;
  c.ff = parsed.shape.ff;
  c.rope_base = parsed.shape.rope_base;
  c.mask_token = parsed.mask_token;
  c.is_causal = parsed.is_causal;
  for (uint32_t k = 0; k < DF_LAYERS; k++) c.attention_inputs[k] = parsed.target_layer_ids[k] + 1;
  return c;
}

void DfConfig::check_target_layers(uint32_t layers) const {
  for (uint32_t input : attention_inputs)
    if (input >= layers)
      throw std::runtime_error("DFlash 2 needs the mixer after target layer " + std::to_string(input - 1) +
                               "; the model has " + std::to_string(layers) + " layers");
}

bool is_dflash_dir(const std::string &dir) { return shared::is_dflash_dir(dir); }

void Model::init_dflash() {
  dfc_ = read_df_config(opt_.draft_dir);
  df_vocab_ = DraftVocab::read(opt_.draft_dir, shape_.vocab);
  if (shape_.embd != dfc_.embd)
    throw std::runtime_error("DFlash 2 reads hidden states of " + std::to_string(dfc_.embd) +
                             " values; the model's are " + std::to_string(shape_.embd));
  const uint32_t C = last_width();
  kDfShape.validate_cards(C);
  dfc_.check_target_layers(shape_.layers);
  if ((uint32_t)dfc_.mask_token >= shape_.vocab)
    throw std::runtime_error("DFlash 2's mask token is outside the model's vocabulary");
  df_on_ = true;
  if (ngroups() > 1) {
    df_feat_host_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)STEP_MAX_ROWS * DF_FEAT * 2));
    if (tmax_) pdf_feat_host_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)tmax_ * DF_FEAT * 2));
  }
  dfcplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  dfbplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  std::memset(dfcplan_, 0, sizeof(DraftPlan));
  std::memset(dfbplan_, 0, sizeof(DraftPlan));
  dfembed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * dfc_.embd * 4));
  dfex_ = static_cast<float *>(rt_->alloc_host((size_t)2 * DF_LAYERS * C * STEP_MAX_ROWS * dfc_.embd * 4));
  dtop_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)C * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_val_ = static_cast<float *>(rt_->alloc_host((size_t)C * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_n_ = static_cast<uint32_t *>(rt_->alloc_host(C * STEP_MAX_ROWS * 4));
  // The exchanges' events, then one a card: its context pass is done (each list runs on a queue of its own).
  devents_ = std::make_unique<ze::EventPool>(*rt_, (2 * DF_LAYERS + 1) * C);
  dfprompt_ = static_cast<PromptPlan *>(rt_->alloc_host((1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan)));
  dffirst_.assign(opt_.slots, 0);
}

void Model::load_dflash(Card &card) {
  card.df = std::make_unique<DfCard>();
  DfCard &D = *card.df;
  D.vocab = df_vocab_.slice(card.vocab0, card.vocab_n);
  if (!df_vocab_.ids.empty() && D.vocab.count)
    D.token_ids = upload<uint32_t>(card, df_vocab_.ids.data() + D.vocab.offset, D.vocab.count * sizeof(uint32_t));
  const shared::DflashFile file(opt_.draft_dir, kDfShape);
  const size_t part_floats = (size_t)(dfc_.heads / card.C) * DF_SPLITS * DF_PART;
  shared::df_load_card<uint16_t, DF_LAYERS>(
      D, file, kDfShape, card.c, card.C, DF_RING, opt_.slots, part_floats,
      [&](const void *src, size_t bytes) -> void * { return upload<uint8_t>(card, src, bytes); });
}

// A context pass of W rows (the last decode step's features into each slot's ring) or, with block, a block pass of W
// rows whose head reads Wh of them (each block's rows after its first; the first's logits are the decode step's).
void Model::record_df(Card &card, uint32_t W, bool block, uint32_t Wh) {
  DfCard &D = *card.df;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, E = dfc_.embd;
  const shared::DflashRecorder recorder{*lib_, kDfShape, shape_.module("dflash"), card.dev, c, C, DF_SPLITS, DF_ATTN_HEADS,
                                         opt_.trace};
  DraftPlan *pl = block ? D.bplan : D.cplan;
  L.copy(pl, block ? dfbplan_ : dfcplan_, sizeof(DraftPlan));
  if (!block) {
    recorder.record(L, D, W, false, *devents_, dfex_);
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
  const bool peer = card.p2p && W > 1;
  recorder.record(L, D, W, true, *devents_, dfex_, peer ? card.xp : nullptr,
                  peer ? group_card(card.g, 1 - c).xp : nullptr);
  const uint32_t *nhead = &pl->nhead;
  auto head = [&](const char *name) { return kernel(card.dev, rows_module("common", Wh), name); };
  const uint32_t units = E / 32 * Wh, gs = E;
  L.launch(head("quantize_a8"), {D.hn, gs, gs, Wh, card.xa8}, (units + 3) / 4, 1, 1, 64);
  if (df_vocab_.ids.empty()) {
    matvec(L, card, card.head, card.xa8, card.logits, Wh, nhead);
  } else if (D.vocab.count) {
    const auto &m = card.head;
    const uint32_t lanes = lanes_for(m.type, m.K), group = 4 * (lib_->arch(card.dev).vector_sg / lanes);
    L.launch(kernel(card.dev, mv_module(m.type, lanes, Wh), "matvec_indexed"),
             {m.p, m.rows, m.bpr, card.xa8, m.K, (uint32_t)a8_bytes(m.K), nhead, card.logits, card.vocab_n,
              card.grids, D.token_ids, card.vocab0, D.vocab.count}, (D.vocab.count + group - 1) / group, 1, 1, 64);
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
  if (view.source == RowSource::prompt) {
    shared::check_df_suffixes(view, runs, pplan_, dfprompt_);
    dfcplan_->nrows = 0;  // prompt_list already wrote the ring
    if (blocks.empty()) return {};
  } else {
    std::array<shared::DfUpload, PROMPT_MAX_RUNS> uploads;
    shared::df_context_plan(*dfcplan_, view, runs, *plan_, nullptr, uploads);
  }
  return df_submit(blocks.data(), (uint32_t)blocks.size());
}

DfCandidates Model::df_submit(const DfBlock *blocks, uint32_t nblocks) {
  const uint32_t lg = ngroups() - 1, C = last_width();
  const auto span = std::span(blocks, nblocks);
  const GgufTensor &te = token_embedding_;
  const auto to_float = nblocks ? ggml_get_type_traits((ggml_type)te.type)->to_float : nullptr;
  const shared::DflashPassConfig cfg{C, opt_.slots, DF_WINDOW, dfc_.mask_token, dfc_.is_causal, dffirst_};
  const shared::DflashCandidateView cand{C, opt_.candidates, dtop_idx_, dtop_val_, dtop_n_};
  if (nblocks) {
    const auto v = shared::df_validate_blocks(span, opt_.slots);
    const shared::DflashBlockKey key{shared::df_pow2_width(v.total_rows), shared::df_pow2_width(v.head_rows)};
    for (uint32_t c = 0; c < C; c++) group_card(lg, c).df->last = key;
  }
  return shared::df_submit_pass(
      cfg, dfcplan_->nrows, *dfbplan_, span, cand,
      [&](uint32_t r, int32_t tok) {
        to_float(te.data + (uint64_t)tok * te.row_bytes(), dfembed_ + (size_t)r * dfc_.embd, dfc_.embd);
      },
      [&](bool empty_ctx) {
        for (uint32_t i = 0; i < devents_->size(); i++) ZE_CHECK(zeEventHostReset((*devents_)[i]));
        if (empty_ctx)
          for (uint32_t c = 0; c < C; c++) ZE_CHECK(zeEventHostSignal((*devents_)[2 * DF_LAYERS * C + c]));
      },
      [&](uint32_t c, uint32_t ctx_width) -> ze::List & { return *group_card(lg, c).df->ctx_lists.at(ctx_width); },
      [&](uint32_t c, shared::DflashBlockKey key) -> ze::List & { return *group_card(lg, c).df->block_lists.at(key); },
      [&](uint32_t raw) { return (int32_t)df_vocab_.token(raw); });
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
  std::vector<float> v((size_t)STEP_MAX_ROWS * dfc_.embd);
  Card &card = group_card(ngroups() - 1, 0);
  card.up->copy(v.data(), card.df->hn, v.size() * 4);
  card.up->synchronize();
  return v;
}

}  // namespace engine::qwen4
