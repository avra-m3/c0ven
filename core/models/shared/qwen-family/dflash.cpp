// DFlash 2: bind target taps, embeddings, group exchanges and the output head to the shared block recorder.
#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/multirow.h"
#include "models/shared/qwen-family/migration.h"
#include "models/shared/dflash_migration.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/dflash_record.h"

namespace engine::qwen_family {

using namespace detail;

std::vector<uint16_t> read_df_tensor(const std::string &dir, const std::string &name, size_t elements) {
  return shared::read_dflash_tensor(dir, name, elements, shared::read_dflash_config(dir).shape);
}

DfConfig read_df_config(const std::string &dir, shared::DfFeature feature) {
  auto parsed = shared::read_dflash_config(dir);
  if (feature == shared::DfFeature::attention_input)
    for (auto &id : parsed.target_layer_ids) ++id;
  return {parsed.shape, parsed.mask_token, parsed.is_causal, feature, std::move(parsed.target_layer_ids)};
}

void DfConfig::check_target_layers(uint32_t layers) const {
  for (auto id : targets) {
    if (id < layers) continue;
    const auto why = feature == shared::DfFeature::attention_input
                         ? "needs the mixer after target layer " + std::to_string(id - 1)
                         : "reads layer " + std::to_string(id);
    throw std::runtime_error("DFlash 2 " + why + "; the model has " + std::to_string(layers) + " layers");
  }
}

void Runtime::init_dflash(shared::DfFeature feature, Transition *tx) {
  dfc_ = tx ? tx->source.dfc_ : read_df_config(opt_.draft_dir, feature);
  if (tx) tx->move.drain.host(tx->source.df_vocab_.ids.size() * sizeof(uint32_t));
  df_vocab_ = tx ? tx->source.df_vocab_ : shared::DraftVocab::read(opt_.draft_dir, shape_.vocab);
  full_vocabulary = df_vocab_.ids.empty();
  if (shape_.embd != dfc_.shape.embd)
    throw std::runtime_error("DFlash 2 reads hidden states of " + std::to_string(dfc_.shape.embd) +
                             " values; the model's are " + std::to_string(shape_.embd));
  const uint32_t C = last_width();
  dfc_.shape.validate_cards(C);
  dfc_.check_target_layers(shape_.layers);
  if ((uint32_t)dfc_.mask_token >= shape_.vocab)
    throw std::runtime_error("DFlash 2's mask token is outside the model's vocabulary");
  if (tx)
    shared::df_rebind_selector(selector, tx->source.selector, *rt_, tx->move.drain);
  else
    selector = shared::df_load_selector(opt_.draft_dir, dfc_.shape, shape_.vocab, *rt_);
  df_on_ = true;
  if (ngroups() > 1) {
    df_feat_host_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)STEP_MAX_ROWS * dfc_.shape.feat_dim() * 2));
    std::memset(df_feat_host_, 0, size_t(STEP_MAX_ROWS) * dfc_.shape.feat_dim() * 2);
    if (tmax_) pdf_feat_host_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)tmax_ * dfc_.shape.feat_dim() * 2));
  }
  df_host_.emplace(*rt_, dfc_.shape, C, std::max(opt_.candidates, selector.top_k), shared::DflashHostBuffers::Input::host);
  dfprompt_ = static_cast<PromptPlan *>(rt_->alloc_host((1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan)));
  dffirst_.assign(opt_.slots, 0);
}

void Runtime::load_dflash(Transition *tx) {
  std::optional<shared::DflashFile> file;
  std::vector<shared::DraftOwner> old;
  if (tx) {
    Runtime &source = tx->source;
    for (uint32_t c = 0; c < source.last_width(); ++c) {
      auto &a = source.group_card(source.ngroups() - 1, c);
      old.push_back({*a.df, a.up.get()});
    }
  } else {
    file.emplace(opt_.draft_dir, dfc_.shape);
  }
  for (uint32_t c = 0; c < last_width(); ++c) {
    auto &card = group_card(ngroups() - 1, c);
    card.df = std::make_unique<DfCard>();
    DfCard &D = *card.df;
    D.projected = selector.projected;
    D.load_vocab(df_vocab_, card.vocab0, card.vocab_n,
                 [&](const void *src, size_t bytes) { return upload<uint32_t>(card, src, bytes); });
    auto put = [&](const void *src, size_t bytes) -> void * { return upload<uint8_t>(card, src, bytes); };
    if (tx)
      shared::df_rebind(D, dfc_.shape, c, card.C, opt_.slots, put, *card.up, old, tx->transfer);
    else
      shared::df_load_card(D, *file, dfc_.shape, c, card.C, opt_.slots, put);
  }
}

// A context pass of W rows (the last decode step's features into each slot's ring) or, with block, a block pass of W
// rows whose head reads Wh of them (each block's rows after its first; the first's logits are the decode step's).
void Runtime::record_df(Card &card, uint32_t W, bool block, uint32_t Wh) {
  DfCard &D = *card.df;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, E = dfc_.shape.embd;
  const shared::DflashRecorder recorder{*lib_, dfc_.shape, df_module_, card.dev, c, C, opt_.trace};
  DraftPlan *pl = block ? D.bplan : D.cplan;
  L.copy(pl, block ? df_host_->block : df_host_->ctx, sizeof(DraftPlan));
  if (!block) {
    recorder.record(L, D, W, false, df_host_->events, df_host_->staged);
    L.signal(df_host_->ready(c));
    L.close();
    D.ctx_lists[W] = std::move(list);
    return;
  }
  const shared::DflashBlockKey key{W, Wh};
  if (opt_.trace) {
    D.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(8192 * 8));
    L.trace(D.trace[key], 8192);
  }
  L.wait({df_host_->ready(c)});  // the ring holds the context's keys and values
  L.copy(D.h, df_host_->embed, (size_t)W * E * 4);
  const bool peer = C > 1 && card.p2p && W > 1;
  recorder.record(L, D, W, true, df_host_->events, df_host_->staged, peer ? card.xp : nullptr,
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
  const uint32_t k = df_host_->k;
  uint32_t *ti = df_host_->indices + (size_t)c * STEP_MAX_ROWS * k;
  float *tv = df_host_->values + (size_t)c * STEP_MAX_ROWS * k;
  L.launch(head("topk_rows"), {card.logits, card.vocab_n, D.vocab.count, k, D.vocab.offset, nhead, ti, tv,
                               df_host_->counts + (size_t)c * STEP_MAX_ROWS},
           Wh, 1, 1, 1024);
  L.close();
  D.block_lists[key] = std::move(list);
}

DfCandidates Runtime::df_pass(const StepIn *ctx, uint32_t nctx, const DfBlock *blocks, uint32_t nblocks) {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  shared::df_fill_context_plan(*df_host_->ctx, ctx, nctx, opt_.slots);
  return df_submit(blocks, nblocks);
}

DfCandidates Runtime::df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                 std::span<const DfBlock> blocks) {
  shared::df_context_plan(*df_host_->ctx, view, runs, *plan_, pplan_, dfprompt_);
  if (!df_host_->ctx->nrows && blocks.empty()) return {};
  return df_submit(blocks.data(), (uint32_t)blocks.size());
}

DfCandidates Runtime::df_submit(const DfBlock *blocks, uint32_t nblocks) {
  const uint32_t lg = ngroups() - 1, C = last_width();
  const auto span = std::span(blocks, nblocks);
  const GgufTensor &te = token_embedding_;
  const auto to_float = nblocks ? row_decoder_for(te.type) : nullptr;
  const shared::DflashPassConfig cfg{C, opt_.slots, dfc_.shape.sliding_window, dfc_.mask_token, dfc_.is_causal, dffirst_};
  if (nblocks) {
    const auto v = shared::df_validate_blocks(span, opt_.slots);
    const shared::DflashBlockKey key{shared::df_pow2_width(v.total_rows), shared::df_pow2_width(v.head_rows)};
    for (uint32_t c = 0; c < C; c++) group_card(lg, c).df->last = key;
  }
  return df_host_->submit(
      cfg, span, df_vocab_,
      [&](uint32_t r, int32_t tok) {
        to_float(te.data + (uint64_t)tok * te.row_bytes(), df_host_->embed + (size_t)r * dfc_.shape.embd, dfc_.shape.embd);
      },
      [&](uint32_t c, uint32_t ctx_width) -> ze::List & { return *group_card(lg, c).df->ctx_lists.at(ctx_width); },
      [&](uint32_t c, shared::DflashBlockKey key) -> ze::List & { return *group_card(lg, c).df->block_lists.at(key); });
}

void Runtime::df_start(uint32_t slot, uint32_t first) {
  if (!df_on_ || slot >= opt_.slots) throw std::runtime_error("no such DFlash 2 slot");
  dffirst_[slot] = first;
}

bool Runtime::df_on_card(uint32_t c) const { return df_on_ && cards_.at(c)->df; }

std::vector<TraceRow> Runtime::df_trace(uint32_t c) const {
  const DfCard *D = df_on_ ? cards_.at(c)->df.get() : nullptr;
  if (!D || !D->last.width || !D->trace.count(D->last)) return {};
  return trace_rows(*D->block_lists.at(D->last), D->trace.at(D->last), rt_->cards()[c]);
}

std::vector<uint16_t> Runtime::df_features(uint32_t row) {
  if (!df_on_ || row >= STEP_MAX_ROWS) throw std::runtime_error("no such DFlash 2 features");
  std::vector<uint16_t> v(dfc_.shape.feat_dim());
  Card &card = group_card(ngroups() - 1, 0);
  card.up->copy(v.data(), card.df->feat + (size_t)row * dfc_.shape.feat_dim(), dfc_.shape.feat_dim() * 2);
  card.up->synchronize();
  return v;
}

std::vector<float> Runtime::df_hidden() {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  std::vector<float> v((size_t)STEP_MAX_ROWS * dfc_.shape.embd);
  Card &card = group_card(ngroups() - 1, 0);
  card.up->copy(v.data(), card.df->hn, v.size() * 4);
  card.up->synchronize();
  return v;
}

}  // namespace engine::qwen_family
