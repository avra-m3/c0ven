// Qwen decode services the PLE table, staged KV and routed misses in layer order.
#include <atomic>
#include <chrono>
#include <cstring>
#include <immintrin.h>

#include "model_impl.h"

namespace engine::QWEN_MODEL {

using namespace detail;

void Model::init_decode_events() {
  decode_ = {};
  miss_events_.reset();
  if (host_poll_) return;
  for (uint32_t l = 0; l < shape_.layers; ++l)
    decode_.add(l, kv_staged_ && shape_.attn(l), share_ || !host_layers_[l]->uncached.empty());
  if (decode_.size()) miss_events_ = std::make_unique<ze::EventPool>(*rt_, decode_.size());
}

void Model::run_decode(uint32_t key, bool kvs, const StepIn *rows, uint32_t n, StepInput input) {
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

  std::vector<CpuExperts::Job> jobs;
  qwen_family::ExpertLeases leases{cold_.get(), {}};
  std::vector<float> xs(size_t(n) * E);
  auto compute = [&](uint32_t l) {
    jobs.clear();
    leases.held.clear();
    HostLayer &hl = *host_layers_[l];
    for (uint32_t r = 0; r < n; r++) {
      MissJob &J = jobs_[size_t(l) * STEP_MAX_ROWS + r];
      if (host_poll_) await_step(J.seq, l, "experts");
      if (opt_.adapt_swaps) note_routing(l, J.all, shape_.used, input == StepInput::decode ? 1.0f : kPromptRouting);
      if (!J.nmiss) continue;
      std::memcpy(xs.data() + size_t(r) * E, J.x, E * 4);
      for (uint32_t k = 0; k < J.nmiss; k++) jobs.push_back({leases.get(hl, J.ids[k]), r, J.w[k]});
    }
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
    for (uint32_t i = 0; i < decode_.size(); ++i) ZE_CHECK(zeEventHostReset((*miss_events_)[i]));
    for (uint32_t g = 0; g < ngroups(); g++) {
      const Group &grp = groups_[g];
      const auto parts = decode_.group(kvs, grp.l0, grp.l1);
      const bool holds_ple = grp.l0 <= 1 && 1 < grp.l1;
      auto list = [&](uint32_t c) -> ze::List & { return *group_card(g, c).lists.at(key); };
      auto signal = [&](size_t p) { return zeEventHostSignal((*miss_events_)[parts[p].event]); };
      model_ops::run_split_decode(
          grp.w, parts.size(),
          [&](uint32_t c, uint32_t p) { parts.empty() ? list(c).execute() : list(c).execute_part(p); },
          [&](uint32_t c, uint32_t p) { parts.empty() ? list(c).synchronize() : list(c).synchronize_part(p); },
          [&]() { if (holds_ple) gather_ngram(); },
          [&]() noexcept { return !holds_ple || zeEventHostSignal((*events_)[ngram_ev()]) == ZE_RESULT_SUCCESS; },
          [&](size_t p) {
            const auto &part = parts[p];
            if (!part.kv) return compute(part.layer);
            // The router publishes once, but each rank publishes a different KV page list.
            for (uint32_t c = 1; c < grp.w; ++c) list(c).synchronize_part(static_cast<uint32_t>(p));
            for (uint32_t c = 0; c < grp.w; ++c) stage(group_card(g, c), part.layer);
          },
          [&](size_t p) { ZE_CHECK(signal(p)); },
          [&](size_t p) noexcept { return signal(p) == ZE_RESULT_SUCCESS; },
          []() noexcept { return ze::queue_stuck(); }, []() noexcept { ze::mark_stuck(); });
    }
  }
  if (kv_staged_)
    for (auto &card : cards_)
      for (uint32_t l = card->l0; l < card->l1; l++)
        if (card->layers[l].attn && !flushed[card->dev * shape_.attn_layers() + card->layers[l].idx])
          flush_dec_kv(card->dev, l, rows, n);
}

}  // namespace engine::QWEN_MODEL
