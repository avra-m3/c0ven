// Each model supplies its own fixed MissJob layout. The polling and response loop needs no runtime stride.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <immintrin.h>

#include "cpu/multirow.h"
#include "models/shared/qwen-family/card.h"

namespace engine::qwen_family {

template <class Job>
void Runtime::run_decode(uint32_t key, bool kvs, const StepIn *rows, uint32_t n, StepInput input) {
  using namespace detail;
  const uint32_t E = shape_.embd, step = plan_->step;
  for (uint32_t i = 0; i < events_->size(); i++) ZE_CHECK(zeEventHostReset((*events_)[i]));
  stats_ = {};
  auto gather_ngram = [&] {
    // Layer zero can run before the host publishes the PLE rows.
    int32_t t[STEP_MAX_ROWS], p1[STEP_MAX_ROWS], p2[STEP_MAX_ROWS];
    for (uint32_t r = 0; r < n; r++) t[r] = rows[r].token, p1[r] = rows[r].p1, p2[r] = rows[r].p2;
    ngram_->gather_rows(t, p1, p2, n, ngram_u_);
    ZE_CHECK(zeEventHostSignal((*events_)[ngram_ev()]));
  };
  auto await_step = [&](uint32_t &seq, uint32_t layer, const char *what) {
    std::atomic_ref<uint32_t> published(seq);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0; published.load(std::memory_order_acquire) != step; k++) {
      _mm_pause();
      if ((k & 0xffff) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
        ze::mark_stuck();
        throw std::runtime_error("card did not publish layer " + std::to_string(layer) + "'s " + what);
      }
    }
  };

  qwen_family::ExpertJobs misses(cold_.get());
  std::vector<float> xs(size_t(n) * E);
  auto compute = [&](uint32_t l) {
    HostLayer &hl = *host_layers_[l];
    const auto &jobs = misses.gather(hl, [&](auto append) {
      for (uint32_t r = 0; r < n; r++) {
        Job &J = miss_jobs<Job>(l)[r];
        if (host_poll_) await_step(J.seq, l, "experts");
        if (opt_.adapt_swaps) note_routing(l, J.all, shape_.used, input == StepInput::decode ? 1.0f : kPromptRouting);
        if (!J.nmiss) continue;
        std::memcpy(xs.data() + size_t(r) * E, J.x, E * 4);
        for (uint32_t k = 0; k < J.nmiss; k++) append(J.ids[k], r, J.w[k]);
      }
    });
    if (jobs.empty()) return;
    stats_.misses += (uint32_t)jobs.size();
    stats_.layers_missed++;
    stats_.distinct_misses +=
        cpu_->compute_many(hl.product, jobs, n, xs.data(), E, cpu_y_ + size_t(l) * STEP_MAX_ROWS * E, E);
    if (host_poll_)
      std::atomic_ref<uint32_t>(ans_seq_[16 * l]).store(step, std::memory_order_release);
    else
      _mm_sfence();
  };

  std::vector<uint8_t> flushed(kv_staged_ ? ncards_ * shape_.attn_layers() : 0);
  auto stage = [&](Card &card, uint32_t l) {
    const uint32_t d = card.dev;
    const Layer &L = card.layers[l];
    uint32_t *req = kvs_req_[d] + size_t(L.idx) * kvs_req_stride_;
    if (host_poll_) await_step(req[0], l, "KV misses");
    const uint32_t count = std::min(req[1], kvs_max_miss(shape_));
    if (!count) return;
    // A page in the request can contain cells just written by this step.
    flush_dec_kv(d, l, rows, n);
    flushed[d * shape_.attn_layers() + L.idx] = 1;
    const size_t bytes = size_t(KV_PAGE_CELLS) * card.nkv * shape_.kv_head_bytes();
    auto copy_page = [&](uint64_t i) {
      const size_t at = size_t(req[2 + i]) * bytes;
      std::memcpy(kvs_stage_k_[d] + i * bytes, L.khost + at, bytes);
      std::memcpy(kvs_stage_v_[d] + i * bytes, L.vhost + at, bytes);
    };
    if (count >= 64)
      pool_->run(count, copy_page);
    else
      for (uint32_t i = 0; i < count; ++i) copy_page(i);
    if (host_poll_) std::atomic_ref<uint32_t>(kvs_ans_[d][16 * L.idx]).store(step, std::memory_order_release);
  };

  if (host_poll_) {
    for (uint32_t c = ncards_; c-- > 0;) {
      try {
        cards_[c]->lists.at(key)->execute();
      } catch (...) {
        // Higher-numbered cards have already submitted lists that wait for this peer.
        if (c + 1 < ncards_) ze::mark_stuck();
        throw;
      }
    }
    gather_ngram();
    for (uint32_t l = 0; l < shape_.layers; ++l) {
      if (kv_staged_ && kvs && shape_.attn(l)) {
        const uint32_t g = layer_group_[l];
        for (uint32_t c = 0; c < group_width(g); ++c) stage(group_card(g, c), l);
      }
      compute(l);
    }
    for (auto &card : cards_) card->lists.at(key)->synchronize();
  } else {
    run_decode_events<Job>(key, kvs, rows, n, compute, stage);
  }
  if (kv_staged_)
    for (auto &card : cards_)
      for (uint32_t l = card->l0; l < card->l1; l++)
        if (card->layers[l].attn && !flushed[card->dev * shape_.attn_layers() + card->layers[l].idx])
          flush_dec_kv(card->dev, l, rows, n);
}

template <class Job, class Compute, class Stage>
[[gnu::noinline]] void Runtime::run_decode_events(uint32_t key, bool kvs, const StepIn *rows, uint32_t n,
                                                  Compute &&compute, Stage &&stage) {
  for (uint32_t i = 0; i < decode_.size(); ++i) ZE_CHECK(zeEventHostReset((*miss_events_)[i]));
  auto gather_ngram_rows = [&] {
    int32_t t[STEP_MAX_ROWS], p1[STEP_MAX_ROWS], p2[STEP_MAX_ROWS];
    for (uint32_t r = 0; r < n; r++) t[r] = rows[r].token, p1[r] = rows[r].p1, p2[r] = rows[r].p2;
    ngram_->gather_rows(t, p1, p2, n, ngram_u_);
  };
  auto signal_ngram = [&] { ZE_CHECK(zeEventHostSignal((*events_)[ngram_ev()])); };
  for (uint32_t g = 0; g < ngroups(); g++) {
    const Group &grp = groups_[g];
    const auto parts = decode_.group(kvs, grp.l0, grp.l1);
    const bool holds_ple = grp.l0 <= 1 && 1 < grp.l1;
    auto list = [&](uint32_t c) -> ze::List & { return *group_card(g, c).lists.at(key); };
    model_ops::run_event_decode(
        grp.w, 0, static_cast<uint32_t>(parts.size()),
        [&](uint32_t c) { list(c).execute(); },
        [&](uint32_t c) { list(c).synchronize(); },
        [&] { if (holds_ple) gather_ngram_rows(); },
        [&] { if (holds_ple) signal_ngram(); },
        [&](uint32_t p) {
          const auto &part = parts[p];
          const uint32_t nr = part.kv ? grp.w : 1u;
          for (uint32_t c = 0; c < nr; ++c) miss_events_->synchronize(part.ready + c);
        },
        [&](uint32_t p) {
          const auto &part = parts[p];
          if (!part.kv) return compute(part.layer);
          for (uint32_t c = 0; c < grp.w; ++c) stage(group_card(g, c), part.layer);
        },
        [&](uint32_t p) { ZE_CHECK(zeEventHostSignal((*miss_events_)[parts[p].done])); },
        [] { return ze::queue_stuck(); }, [] { ze::mark_stuck(); });
  }
}

template <class Job, bool Tiled>
std::vector<std::vector<Candidate>> Runtime::step_rows(const StepIn *rows, uint32_t n, bool window, StepInput input) {
  using namespace detail;
  movement_.require_valid();
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a step takes 1 to STEP_MAX_ROWS rows");
  const bool head = input != StepInput::prompt_prefix;
  if (!head && n != STEP_MAX_RUN) throw std::logic_error("a prompt prefix must fill its window");
  if (window)
    for (uint32_t r = 1; r < n; r++) {
      bool same = rows[r].slot == rows[r - 1].slot;
      for (uint32_t q = 0; q + 1 < r && !same; q++)
        if (rows[q].slot == rows[r].slot) throw std::runtime_error("a window has one run of rows a sequence");
      if (same && rows[r].pos != rows[r - 1].pos + 1)
        throw std::runtime_error("a window's run is consecutive positions of one sequence");
    }
  for (uint32_t r = 0; r < n; r++) {
    if (rows[r].slot >= opt_.slots) throw std::runtime_error("slot out of range");
    if (rows[r].pos >= opt_.max_ctx) throw std::runtime_error("position past the context");
  }
  if (!step_fits(rows, n)) throw std::logic_error("the ring cannot hold the step's claims");
  wait_commit();
  const uint32_t W = step_width(n);
  // Streamed: the claim runs unless every row's pages are claimed already (kvs_to_), which only the rows that read
  // every cell (a context within the indexer's width) can be.
  bool kvs = false;
  const uint32_t idx_cells = shape_.idx_cells();
  for (uint32_t r = 0; kv_res_ && r < n && !kvs; r++)
    kvs = rows[r].pos + 1 > idx_cells || kvs_to_[rows[r].slot] <= rows[r].pos;
  bool apart = Tiled;
  if constexpr (Tiled)
    for (uint32_t r = 0; r < n && apart; r++)
      for (uint32_t q = 0; q < r && apart; q++) apart = rows[q].slot != rows[r].slot;
  const bool tiled_gdn = !window && head && apart && W >= 4 && opt_.slots >= 4;
  const uint32_t key = step_list_key(W, !kv_res_ || kvs, head, tiled_gdn);
  last_width_ = key;
  plan_->nrows = n;
  plan_->nhead = input == StepInput::decode ? n : head ? 1 : 0;
  plan_->window = window ? 1 : 0;
  plan_->apart = apart ? 1u : 0u;
  plan_->step++;
  const GgufTensor &te = token_embedding_;
  auto to_float = row_decoder_for(te.type);
  const uint32_t E = shape_.embd;  // a local: the plan's writes below may alias a member
  for (uint32_t r = 0; r < n; r++) {
    const uint32_t flags = r + plan_->nhead >= n ? STEP_ROW_LOGITS : 0;
    plan_->rows[r] = {rows[r].slot, rows[r].pos, (uint32_t)rows[r].token, flags};
    to_float(te.data + (uint64_t)rows[r].token * te.row_bytes(), embed_ + (size_t)r * E, E);
    bool first = true;  // the slot's first row of the step sets its rotation
    for (uint32_t q = 0; q < r; q++) first = first && rows[q].slot != rows[r].slot;
    if (first) set_rope(rows[r].slot, rows[r].pos, true);
  }
  run_decode<Job>(key, kvs, rows, n, input);
  if (*stuck_)
    throw std::runtime_error(kv_staged_ ? "a card gave up waiting for the host (experts or staged KV)"
                                        : "card 0 gave up waiting for the CPU's experts");
  if (kvs) {
    // The claim may have taken any other slot's pages; a step's slot that read every cell is claimed through its
    // position and kKvsAhead pages past it (one past the indexer's width claimed only the cells it chose).
    std::fill(kvs_to_.begin(), kvs_to_.end(), 0);
    for (uint32_t r = 0; r < n; r++) {
      uint32_t &to = kvs_to_[rows[r].slot];
      if (rows[r].pos + 1 <= idx_cells)
        to = std::max(to, std::min(npp_ * KV_PAGE_CELLS, (rows[r].pos / KV_PAGE_CELLS + 1 + kKvsAhead) * KV_PAGE_CELLS));
    }
  }

  std::vector<std::vector<Candidate>> out(n);
  const uint32_t h0 = n - plan_->nhead, last_w = last_width();  // the head's first row
  for (uint32_t r = h0; r < n; r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < last_w; c++) {
      size_t base = ((size_t)c * STEP_MAX_ROWS + r - h0) * opt_.candidates;
      for (uint32_t i = 0; i < top_n_[c * STEP_MAX_ROWS + r - h0]; i++)
        o.push_back({(int32_t)top_idx_[base + i], top_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

}  // namespace engine::qwen_family
