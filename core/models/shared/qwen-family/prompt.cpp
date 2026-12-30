// Submit Qwen prompt runs and feed each recorded list with its next layer of expert weights.
// Lists share one host plan per chunk size. Long attention passes use one run at a time.
#include <immintrin.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>

#include "cpu/multirow.h"
#include "models/shared/qwen-family/card.h"
#include "models/shared/qwen-family/expert_budget.h"
#include "models/shared/qwen-family/prompt_events.h"

namespace engine::qwen_family {

using namespace detail;

namespace {

using namespace qwen_family::prompt_events;

uint32_t bucket(uint32_t n, uint32_t tmax) {
  uint32_t b = 64;
  while (b < n && b < tmax) b *= 2;
  return std::min(b, tmax);
}

}  // namespace

// Layers alternate between two staging slots so a copy can overlap the previous layer's products.
void Runtime::record_prompt_copy(Card &card) {
  PromptCard &P = *card.pc;
  const HostLayer *warm_hl = nullptr;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    P.stage_slot = std::max<uint64_t>(P.stage_slot, hl.pieces.size() * hl.slices[card.c].layout.slot_bytes);
    if (!warm_hl && !hl.pieces.empty()) warm_hl = &hl;
  }
  const auto vision = card.vc ? vision_.stage_slot() : 0;
  const auto stage_bytes = staging_bytes(P.stage_slot, vision);
  if (P.stage_slot)
    P.stage = static_cast<uint8_t *>(rt_->alloc_device_mapped(card.dev, stage_bytes, P.stage_cpu));
  else if (vision)
    P.stage = static_cast<uint8_t *>(rt_->alloc_usm(card.dev, stage_bytes));
  if (card.vc) vision_.bind_slots(*card.vc, P.stage, std::max(P.stage_slot, vision));
  if (P.stage_map.empty()) {
    P.stage_map.assign(shape_.layers, nullptr);
    for (uint32_t l = card.l0; l < card.l1; l++)
      P.stage_map[l] = upload<int32_t>(card, host_layers_[l]->stage_of.data(), shape_.experts * 4);
  }
  if (cold_ && P.stage_slot) {
    // Disk slots have no permanent host address. Wait for routing, even for a full chunk.
    if (!P.routed) P.routed = static_cast<uint32_t *>(rt_->alloc_host(size_t(banks_->experts()) * 4));
    if (!P.stage_cpu && !P.stage_upload) {
      uint64_t bytes = 0;
      for (uint32_t l = card.l0; l < card.l1; ++l) bytes = std::max(bytes, host_layers_[l]->slices[card.c].layout.slot_bytes);
      P.stage_upload = static_cast<uint8_t *>(rt_->alloc_host(bytes));
    }
    return;
  }
  if (P.stage_slot && (copy_2d_arena_ || !P.stage_cpu)) P.copy = prompt_copies(card, staging_now(), copy_count_);
  if (P.stage_cpu && warm_hl) {
    if (!P.routed) P.routed = static_cast<uint32_t *>(rt_->alloc_host(size_t(banks_->experts()) * 4));
    // Written once here, so the first chunk's reads of the counts take no page faults (fetch_experts counts them).
    std::memset(P.routed, 0, size_t(banks_->experts()) * 4);
    // The staging buffer written once by the runtime, through an immediate list: pages touched through the mapping
    // before the runtime's first copy into them fault again after it (ADR-0065), so that copy comes first.
    ze::List warm(*rt_, card.dev, ze::List::immediate, true);
    const HostLayer &hl = *warm_hl;
    const uint64_t piece = hl.slices[card.c].layout.up_off;
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += piece)
      warm.copy(P.stage + off, hl.pieces[0], std::min(piece, 2 * P.stage_slot - off));
    warm.synchronize();
    // Once more through the mapping, after that copy: the first write to each page takes a fault, and pages written
    // before the runtime's first copy fault again after it (ADR-0065). The zeros clobber the copy's bytes; nothing
    // reads the buffer before a chunk stages its experts over them.
    const bool wb = rt_->cards()[card.dev].writeback_mapping;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += 4096) {
      *(volatile uint8_t *)(P.stage_cpu + off) = 0;
      if (wb) ze::flush_cpu_writes(P.stage_cpu + off, 1);
    }
    _mm_sfence();
    std::fprintf(stderr, "engine: card %u: the staging buffer's %.2f GiB touched through the mapping in %.0f ms\n",
                 card.dev, 2.0 * P.stage_slot / (1ull << 30),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    // On one card the CPU also computes the rarest experts, and writes their rows of yg the same way.
    if (opt_.rare_on_cpu && ncards_ == 1 && P.reg0_cpu) {
      const uint64_t bytes = (uint64_t)std::min(tmax_, kFetchRows) * shape_.used * shape_.embd * 2;
      if (!xg_host_) xg_host_ = static_cast<uint16_t *>(rt_->alloc_host(bytes));
      P.xg_host = xg_host_;
      P.yg_cpu = P.reg0_cpu + (reinterpret_cast<uint8_t *>(P.yg) - P.reg[0]);
      uint8_t *yg = reinterpret_cast<uint8_t *>(P.yg);
      for (uint64_t off = 0; off < bytes; off += piece) warm.copy(yg + off, hl.pieces[0], std::min(piece, bytes - off));
      warm.synchronize();
      for (uint64_t off = 0; off < bytes; off += 4096) {
        *(volatile uint8_t *)(P.yg_cpu + off) = 0;
        if (wb) ze::flush_cpu_writes(P.yg_cpu + off, 1);
      }
      _mm_sfence();
    }
  }
}

uint32_t Runtime::fetch_rows() const {
  if (cold_) return tmax_;
  bool any = false;
  for (const auto &card : cards_)
    if (card->pc && card->pc->stage_slot) {
      if (!card->pc->stage_cpu) return 0;
      any = true;
    }
  if (!any) return 0;
  return copy_2d_arena_ ? kFetchRows : tmax_;
}

// The chunk's list copies each layer's routing counts to P.routed and signals kRouted after p_moe_count; it waits
// on kStaged before the staged experts' products. The two slots alternate once kFree of layer l - 2
// says the chunk is done with it. Every expert the chunk routes to is staged before kStaged, so the products are the
// recorded list's; which experts go ahead of the router changes only the time.
void Runtime::fetch_experts(uint32_t dev, const std::vector<std::vector<uint32_t>> &order, bool rare, uint32_t &l) {
  Card &card = *cards_[dev];
  PromptCard &P = *card.pc;
  const bool wb = rt_->cards()[dev].writeback_mapping;
  const uint32_t c = card.c;
  std::optional<ze::List> copy;
  if (!P.stage_cpu) copy.emplace(*rt_, dev, ze::List::immediate, true);
  auto *backing = cold_ ? &cold_->backing() : nullptr;
  const auto slots = backing ? backing->stream_slots(ncards_, std::tuple_size_v<decltype(HostLayer::matrices)>) : 0;
  auto one = [&](const HostLayer &hl, uint8_t *slot, uint32_t e, const ExpertWeights &weights) {
    const auto bytes = hl.slices[c].layout.slot_bytes;
    const auto offset = (slot - P.stage) + uint64_t(hl.stage_of[e]) * bytes;
    uint8_t *to = P.stage_cpu ? P.stage_cpu + offset : P.stage_upload;
    hl.stage(to, c, weights);
    if (copy) {
      copy->copy(P.stage + offset, to, bytes);
      copy->synchronize();
    } else if (wb) {
      ze::flush_cpu_writes(to, bytes);
    }
  };
  // Bounded as ze::List::synchronize is: a list whose engine was reset never signals.
  auto wait = [](ze_event_handle_t e) {
    const ze_result_t r = zeEventHostSynchronize(e, 60'000'000'000ull);
    if (r == ZE_RESULT_NOT_READY) throw std::runtime_error("fetch_experts: the chunk's list stopped signalling");
    ZE_CHECK(r);
  };
  std::vector<uint8_t> done(shape_.experts);
  const uint32_t cpu_rows = rare ? kCpuRows : 0;
  // The thread's page faults while it writes each layer's experts and waits for the router. The load's touch leaves
  // none for the mapping's writes, so any here say the driver moved the buffer, or the CPU's writes fault for another
  // reason, and the chunk was slower for it (ADR-0065).
  long faults = 0;
  for (; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    uint8_t *slot = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    const ze_event_handle_t routed = (*pevents_)[pev(kRouted, l, c)];
    if (l >= card.l0 + 2) wait((*pevents_)[pev(kFree, l - 2, c)]);
    rusage r0 = {};
    getrusage(RUSAGE_THREAD, &r0);
    std::fill(done.begin(), done.end(), 0);
    for (uint32_t e : order[l]) {
      const ze_result_t status = zeEventQueryStatus(routed);
      if (status == ZE_RESULT_SUCCESS) break;
      if (status != ZE_RESULT_NOT_READY) ZE_CHECK(status);
      if (!hl.arena[e]) continue;  // Never issue speculative SSD reads.
      one(hl, slot, e, hl.weights[e]);
      done[e] = 1;
    }
    wait(routed);
    const std::span<const uint32_t> cnt(P.routed + banks_->offsets()[l], shape_.experts);
    hl.stage_routed(cnt, done, cpu_rows, shared::MissLeases(backing, slots),
                    [&](uint32_t e, const auto &w) { one(hl, slot, e, w); });
    if (P.stage_cpu) (void)ze::readback_mapped_byte(P.stage_cpu, wb);
    rusage r1 = {};
    getrusage(RUSAGE_THREAD, &r1);
    faults += r1.ru_minflt - r0.ru_minflt + r1.ru_majflt - r0.ru_majflt;
    ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kStaged, l, c)]));
  }
  if (faults > 0)
    std::fprintf(stderr, "engine: card %u: a short chunk's writes to the staging buffer took %ld page faults\n", dev,
                 faults);
}

void Runtime::rare_experts(uint32_t &l) {
  PromptCard &P = *cards_[0]->pc;
  const bool wb = rt_->cards()[0].writeback_mapping;
  const uint32_t E = shape_.embd;
  struct Rows {
    uint32_t base, n, tok;  // the expert's first row in xg and yg, its row count, and its first row here
  };
  std::vector<Rows> rows;
  std::vector<CpuExperts::Job> jobs;
  std::vector<float> x, y;
  std::vector<uint16_t> y16;
  std::vector<uint8_t> uncached(shape_.experts);
  for (; l < shape_.layers; l++) {
    const ze_result_t r = zeEventHostSynchronize((*pevents_)[pev(kXg, l, 0)], 60'000'000'000ull);
    if (r == ZE_RESULT_NOT_READY) throw std::runtime_error("the chunk's list stopped signalling");
    ZE_CHECK(r);
    const HostLayer &hl = *host_layers_[l];
    const uint32_t *cnt = P.routed + banks_->offsets()[l];
    std::fill(uncached.begin(), uncached.end(), 0);
    for (uint32_t e : hl.uncached) uncached[e] = 1;
    rows.clear(), jobs.clear();
    uint32_t tok = 0, base = 0;
    for (uint32_t e = 0; e < shape_.experts; e++) {
      const uint32_t n = cnt[e];
      if (n && uncached[e] && n <= kCpuRows) {
        rows.push_back({base, n, tok});
        for (uint32_t i = 0; i < n; i++) jobs.push_back({hl.weights[e], tok++, 1.0f});
      }
      base += n;
    }
    if (tok) {
      x.resize((size_t)tok * E), y.resize((size_t)tok * E), y16.resize((size_t)tok * E);
      const bool pairs = quant_pairs_sigma(hl.product.spec().gate_type);  // p_moe_scatter's order of xg
      pool_->run(rows.size(), [&](uint64_t i) {
        const Rows &g = rows[i];
        for (uint32_t j = 0; j < g.n; j++) {
          float *v = x.data() + (size_t)(g.tok + j) * E;
          ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(P.xg_host + (size_t)(g.base + j) * E), v, E);
          if (pairs)
            for (uint32_t k = 0; k + 3 < E; k += 4) std::swap(v[k + 1], v[k + 2]);
        }
      });
      cpu_->compute_many(hl.product, jobs, tok, x.data(), E, y.data(), E);
      pool_->run(tok, [&](uint64_t i) {
        ggml_fp32_to_fp16_row(y.data() + i * E, reinterpret_cast<ggml_fp16_t *>(y16.data() + i * E), E);
      });
      uint16_t *to = reinterpret_cast<uint16_t *>(P.yg_cpu);
      for (const Rows &g : rows) {
        std::memcpy(to + (size_t)g.base * E, y16.data() + (size_t)g.tok * E, (size_t)g.n * E * 2);
        if (wb) ze::flush_cpu_writes(to + (size_t)g.base * E, (size_t)g.n * E * 2);
      }
      (void)ze::readback_mapped_byte(P.yg_cpu, wb);  // returns once the writes before it have reached the card
    }
    ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kCpu, l, 0)]));
  }
}

Runtime::Staging Runtime::staging_now() const {
  Staging st(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++)
    for (uint32_t e : host_layers_[l]->uncached) {
      // From the arena piece, not the weights: a swap's outgoing expert reads from the piece the swap thread filled
      // until its move into this one is settled (settle_moves).
      const HostLayer &hl = *host_layers_[l];
      uint8_t *p = hl.arena[e];
      st[l].push_back(hl.view(p));
    }
  return st;
}

// The copy list that stages each layer's experts st names, from their arena pieces. A swap leaves each staging slot's
// piece where it was (swap_maps), so the list is recorded again only when the uncached experts grow or shrink
// (kv_share.cpp). copies: the list's copies.
std::unique_ptr<ze::List> Runtime::prompt_copies(Card &card, const Staging &st, uint32_t &copies) {
  PromptCard &P = *card.pc;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular, true);
  ze::List &L = *list;
  const uint64_t f0 = card.ff0;
  copies = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    const std::vector<ExpertWeights> &sw = st[l];
    if (l >= card.l0 + 2) L.wait({(*pevents_)[pev(kFree, l - 2, card.c)]});
    uint8_t *slot = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    const uint64_t half = card.ff * hl.gate_row_bytes, dpart = hl.slices[card.c].down;
    const uint64_t d0 = hl.slices[card.c].down0;
    // Experts adjacent in the arena (load lays them out so) take one region copy a matrix: each copy has a fixed
    // cost, higher from the anonymous arena (docs/measurements/MEASUREMENTS.md#2026-10-17-anon-arena-default). A run ends at a
    // piece's end or where a swap put an expert in a spare piece.
    const uint64_t stride = align256(2 * hl.gate_bytes + hl.down_bytes);
    if (!rt_->cards()[card.dev].copy_2d_arena) {
      for (size_t i = 0; i < sw.size(); i++) {
        const ExpertWeights &w = sw[i];
        uint8_t *dst = slot + i * hl.slices[card.c].layout.slot_bytes;
        L.copy(dst, w.gate + f0 * hl.gate_row_bytes, half);
        L.copy(dst + hl.slices[card.c].layout.up_off, w.up + f0 * hl.gate_row_bytes, half);
        L.copy(dst + hl.slices[card.c].layout.down_off, w.down + d0, dpart);
        copies += 3;
      }
    } else {
      for (size_t i = 0, n; i < sw.size(); i += n) {
        const ExpertWeights &w = sw[i];
        for (n = 1; i + n < sw.size(); n++) {
          const ExpertWeights &x = sw[i + n];
          if (x.gate != w.gate + n * stride || x.up != w.up + n * stride || x.down != w.down + n * stride) break;
        }
        uint8_t *dst = slot + i * hl.slices[card.c].layout.slot_bytes;
        L.copy_rows(dst, hl.slices[card.c].layout.slot_bytes, w.gate + f0 * hl.gate_row_bytes, stride, half, n);
        L.copy_rows(dst + hl.slices[card.c].layout.up_off, hl.slices[card.c].layout.slot_bytes, w.up + f0 * hl.gate_row_bytes, stride, half, n);
        L.copy_rows(dst + hl.slices[card.c].layout.down_off, hl.slices[card.c].layout.slot_bytes, w.down + d0, stride, dpart, n);
        copies += 3;
      }
    }
    L.signal((*pevents_)[pev(kStaged, l, card.c)]);
  }
  L.close();
  return list;
}

// The list for chunks of up to T rows in up to `runs` runs (1 or PROMPT_MAX_RUNS).
ze::List &Runtime::prompt_list(Card &card, uint32_t T, uint32_t runs) {
  PromptCard &P = *card.pc;
  const uint32_t key = runs << 16 | T;
  auto it = P.lists.find(key);
  if (it != P.lists.end()) return *it->second;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  if (opt_.trace) {
    const size_t cap = 1 << 16;
    P.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(cap * 8));
    L.trace(P.trace[key], cap);
  }
  record_prompt(L, card, T, runs);
  L.close();
  ze::List &ref = *list;
  P.lists[key] = std::move(list);
  return ref;
}

std::vector<Candidate> Runtime::prompt(uint32_t slot, uint32_t pos0, const int32_t *tokens, uint32_t n, int32_t p1,
                                     int32_t p2, const int32_t *next, uint32_t next_n) {
  const PromptRun run{slot, pos0, tokens, n, p1, p2};
  return std::move(prompt_runs(&run, 1, next, next_n)[0]);
}

std::vector<std::vector<Candidate>> Runtime::prompt_runs(const PromptRun *runs, uint32_t nruns, const int32_t *next,
                                                       uint32_t next_n) {
  movement_.require_valid();
  if (ze::queue_stuck()) throw std::runtime_error("cannot run a prompt on a stuck queue");
  if (tmax_ == 0) throw std::runtime_error("the prompt path is off");
  if (nruns == 0 || nruns > PROMPT_MAX_RUNS) throw std::runtime_error("a prompt chunk takes 1 to 4 runs");
  uint32_t n = 0;
  for (uint32_t r = 0; r < nruns; r++) {
    const PromptRun &q = runs[r];
    if (q.slot >= opt_.slots) throw std::runtime_error("slot out of range");
    if (q.n == 0 || q.n > tmax_) throw std::runtime_error("prompt chunk out of range");
    if (q.pos0 > opt_.max_ctx || q.n > opt_.max_ctx - q.pos0) throw std::runtime_error("prompt past the context");
    if (df_on_ && q.draft_rows > std::min<uint32_t>(q.n, dfc_.shape.sliding_window))
      throw std::invalid_argument("DFlash suffix past the run or window");
    for (uint32_t k = 0; k < r; k++)
      if (runs[k].slot == q.slot) throw std::runtime_error("a prompt chunk takes one run a sequence");
    n += q.n;
  }
  if (n > tmax_) throw std::runtime_error("prompt chunk out of range");
  if (nruns > 1) next = nullptr;
  wait_commit();
  movement_.join_move();  // the staging copies read arena places the last swap round still fills
  if (copies_dirty_) {
    bool any_copy = false;
    for (auto &card : cards_) any_copy |= (card->pc && card->pc->copy);
    if (any_copy) {
      const auto t0 = std::chrono::steady_clock::now();
      const Staging st = staging_now();
      for (auto &card : cards_) {
        if (!card->pc || !card->pc->copy) continue;
        if (copy_2d_arena_)
          retired_.push_back(std::move(card->pc->copy));
        else
          card->pc->copy.reset();
        card->pc->copy = prompt_copies(*card, st, copy_count_);
      }
      std::fprintf(stderr, "engine: the prompt path's staging copies recorded again in %.1f ms, %u copies a card\n",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                   copy_count_);
    }
    copies_dirty_ = false;
  }
  const uint32_t T = bucket(n, tmax_), R = nruns > 1 ? PROMPT_MAX_RUNS : 1;
  const uint32_t frows = fetch_rows();
  std::vector<bool> card_fetch(ncards_, false);
  bool any_fetch = false;
  for (uint32_t d = 0; d < ncards_; d++) {
    card_fetch[d] = cards_[d]->pc->stage_slot > 0 && T <= frows && (cold_ || cards_[d]->pc->stage_cpu);
    any_fetch |= card_fetch[d];
  }
  const bool rare = ncards_ == 1 && card_fetch[0] && T <= kFetchRows && cards_[0]->pc->xg_host != nullptr;
  std::vector<ze::List *> lists;
  for (auto &card : cards_) {
    lists.push_back(&prompt_list(*card, T, R));
    card->pc->last = R << 16 | T;
  }

  ++plan_->step;
  pplan_[0] = {n, runs[0].pos0, runs[0].slot, 0};
  if (df_on_) std::fill_n(dfprompt_, 1 + PROMPT_MAX_RUNS, PromptPlan{});
  prows_[0] = std::min(n, T / 2), prows_[1] = n - prows_[0];  // each card's rows when they split (prompt_list)
  head_plan_->nrows = nruns;
  head_plan_->nhead = nruns;
  const GgufTensor &te = token_embedding_;
  auto to_float = row_decoder_for(te.type);
  std::vector<uint32_t> row0(nruns);
  for (uint32_t r = 0, at = 0; r < PROMPT_MAX_RUNS; r++) {
    if (r >= nruns) {
      pplan_[1 + r] = {0, 0, 0, 0};
      continue;
    }
    const PromptRun &q = runs[r];
    row0[r] = at;
    pplan_[1 + r] = {q.n, q.pos0, q.slot, at};
    if (df_on_) shared::df_pack_prompt(dfprompt_, r, pplan_[1 + r], q.draft_rows, dfc_.shape.sliding_window);
    // The positions of the run's cells, from its first block's first cell (step.h).
    uint32_t *ppos = ppos_ + (size_t)r * ppos_run();
    const uint32_t base = q.pos0 / shape_.idx_block * shape_.idx_block;
    for (uint32_t e = 0; e < q.pos0 + q.n - base; e++) {
      const auto p = position(q.slot, base + e);
      for (uint32_t k = 0; k < 3; k++) ppos[4 * e + k] = p[k];
    }
    pool_->run(q.n, [&](uint64_t t) {
      const uint32_t E = shape_.embd;
      to_float(te.data + (uint64_t)q.tokens[t] * te.row_bytes(), pembed_ + (at + t) * E, E);
    });
    place_images(q.slot, q.pos0, q.n, at);
    at += q.n;
  }
  for (uint32_t i = 0; i < pevents_->size(); i++) ZE_CHECK(zeEventHostReset((*pevents_)[i]));
  // A short chunk's uncached experts, each layer's hottest first by the swap counts (then by id): a thread a card
  // fetches them (fetch_experts). A thread that fails signals its card's remaining kStaged, so the lists end, and
  // its error is thrown once they have.
  std::vector<std::vector<uint32_t>> order;
  std::vector<std::exception_ptr> fetch_err(ncards_);
  std::vector<std::exception_ptr> kv_err(ncards_);
  bool has_short = false;
  for (uint32_t r = 0; r < nruns; r++) has_short |= runs[r].n <= PROMPT_SHORT_RUN;
  auto signal_kv_card = [&](uint32_t d) {
    if (!kv_staged_ || ze::queue_stuck()) return;
    const Card &card = *cards_[d];
    const uint32_t c = card.c;
    for (uint32_t l = card.l0; l < card.l1; l++) {
      if (!card.layers[l].attn) continue;
      const uint32_t a = card.layers[l].idx;
      zeEventHostSignal((*pevents_)[pev(kKvFlushDone, a, c)]);
      zeEventHostSignal((*pevents_)[pev(kKvShortReady, a, c)]);
      for (uint32_t r = 0; r < R; r++)
        for (uint32_t ti = 0; ti < kv_tiles_; ti++)
          zeEventHostSignal((*pevents_)[pev_kv_tile(false, a, r, ti, c)]);
    }
  };
  auto signal_staging = [&](uint32_t d, uint32_t first = 0) {
    const Card &card = *cards_[d];
    for (uint32_t l = std::max(card.l0, first); l < card.l1 && !ze::queue_stuck(); l++)
      if (zeEventHostSignal((*pevents_)[pev(kStaged, l, card.c)]) != ZE_RESULT_SUCCESS) ze::mark_stuck();
  };
  // Even when a stuck queue skips cleanup, join before destroying the workers' captures.
  std::vector<std::jthread> fetchers, kv_workers;
  uint32_t expected_submitted = 0, next_cpu = 0, next_fetch = 0;
  for (uint32_t d = 0; d < ncards_; d++) expected_submitted += (cards_[d]->pc->stage_slot && !card_fetch[d]) ? 2 : 1;
  uint32_t submitted = 0;
  bool ngram_signaled = false;
  auto drain = [&] {
    for (uint32_t d = 0; d < ncards_; d++) {
      lists[d]->synchronize();
      if (cards_[d]->pc->stage_slot && !card_fetch[d]) cards_[d]->pc->copy->synchronize();
    }
    submitted = 0;
  };
  auto cleanup = [&] {
    if (!submitted || ze::queue_stuck()) return;
    if (submitted != expected_submitted) {
      ze::mark_stuck();
      return;
    }
    if (!ngram_signaled && zeEventHostSignal((*pevents_)[pev(kNgram, 0, 0)]) != ZE_RESULT_SUCCESS) {
      ze::mark_stuck();
      return;
    }
    if (rare)
      for (uint32_t l = next_cpu; l < shape_.layers && !ze::queue_stuck(); l++)
        if (zeEventHostSignal((*pevents_)[pev(kCpu, l, 0)]) != ZE_RESULT_SUCCESS) ze::mark_stuck();
    for (uint32_t d = next_fetch; d < ncards_; d++)
      if (card_fetch[d]) signal_staging(d);
    if (kv_staged_)
      for (uint32_t d = kv_workers.size(); d < ncards_; d++) signal_kv_card(d);
    for (auto &x : fetchers)
      if (x.joinable()) x.join();
    for (auto &x : kv_workers)
      if (x.joinable()) x.join();
    if (!ze::queue_stuck()) drain();
  };
  struct Guard {
    decltype(cleanup) &unwind;
    ~Guard() {
      try {
        unwind();
      } catch (...) {
        ze::mark_stuck();
      }
    }
  } guard{cleanup};
  if (any_fetch) {
    order.resize(shape_.layers);
    for (uint32_t l = 0; l < shape_.layers; l++) {
      order[l] = host_layers_[l]->uncached;
      if (!opt_.adapt_swaps) continue;  // fixed staging slots are already in ID order
      const float *u = &use_[banks_->offsets()[l]];
      std::sort(order[l].begin(), order[l].end(),
                [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    }
  }
  for (uint32_t d = ncards_; d-- > 0;) {
    if (cards_[d]->pc->stage_slot && !card_fetch[d]) {
      cards_[d]->pc->copy->execute();
      ++submitted;
    }
    lists[d]->execute();
    ++submitted;
  }
  for (; next_fetch < ncards_; next_fetch++) {
    if (!card_fetch[next_fetch]) continue;
    fetchers.emplace_back([this, d = next_fetch, rare, &order, &fetch_err, &signal_staging] {
      uint32_t next = cards_[d]->l0;
      try {
        fetch_experts(d, order, rare, next);
      } catch (...) {
        fetch_err[d] = std::current_exception();
        signal_staging(d, next);
      }
    });
  }
  if (kv_staged_) {
    for (uint32_t d = 0; d < ncards_; d++) {
      kv_workers.emplace_back([&, d] {
        try {
          Card &card = *cards_[d];
          const uint32_t c = card.c;
          const uint64_t row_bytes = (uint64_t)card.nkv * shape_.kv_head_bytes();
          const uint64_t v_off = (uint64_t)T * row_bytes;
          ze_event_handle_t prev_done[2] = {nullptr, nullptr};
          uint32_t card_a = 0;
          std::vector<uint32_t> attn_l;
          for (uint32_t l = card.l0; l < card.l1; l++)
            if (card.layers[l].attn) attn_l.push_back(l);
          if (!has_short)
            for (uint32_t l : attn_l)
              ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kKvShortReady, card.layers[l].idx, c)]));
          auto wait_kv = [](ze_event_handle_t e) {
            if (ze::queue_stuck()) throw std::runtime_error("kv_worker: the chunk's list is stuck");
            const ze_result_t r = zeEventHostSynchronize(e, 60'000'000'000ull);
            if (r == ZE_RESULT_NOT_READY) {
              ze::mark_stuck();
              throw std::runtime_error("kv_worker: the chunk's list stopped signalling");
            }
            ZE_CHECK(r);
          };
          for (uint32_t l : attn_l) {
            Layer &L = card.layers[l];
            const uint32_t a = L.idx;
            wait_kv((*pevents_)[pev(kKvFlushReady, a, c)]);
            const uint8_t *src = p_kv_flush_host_[d][card_a % 2];
            for (uint32_t r = 0; r < nruns; r++) {
              for (uint32_t t = 0; t < runs[r].n; t++) {
                const uint32_t pos = runs[r].pos0 + t;
                const uint32_t page = ptab_host_[(size_t)runs[r].slot * npp_ + pos / KV_PAGE_CELLS];
                const uint64_t cell = kv_cell(page, pos);
                const uint64_t src_row = row0[r] + t;
                std::memcpy(L.khost + cell * row_bytes, src + src_row * row_bytes, row_bytes);
                std::memcpy(L.vhost + cell * row_bytes, src + v_off + src_row * row_bytes, row_bytes);
              }
            }
            ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kKvFlushDone, a, c)]));
            card_a++;
            if (has_short) {
              wait_kv((*pevents_)[pev(kKvShortCells, a, c)]);
              for (uint32_t r = 0; r < nruns; r++) {
                if (runs[r].n > PROMPT_SHORT_RUN) continue;
                for (uint32_t k = 0; k < runs[r].n; k++) {
                  const uint32_t y = r * PROMPT_SHORT_RUN + k;
                  const uint32_t nc = p_short_ncells_[d][y];
                  const uint32_t *cpos = p_short_cells_[d] + (size_t)y * shape_.idx_cells();
                  uint8_t *dk = p_short_k_[d] + (size_t)y * shape_.idx_cells() * row_bytes;
                  uint8_t *dv = p_short_v_[d] + (size_t)y * shape_.idx_cells() * row_bytes;
                  for (uint32_t i = 0; i < nc; i++) {
                    const uint32_t pos = cpos[i];
                    const uint32_t page = ptab_host_[(size_t)runs[r].slot * npp_ + pos / KV_PAGE_CELLS];
                    const uint64_t cell = kv_cell(page, pos);
                    std::memcpy(dk + (size_t)i * row_bytes, L.khost + cell * row_bytes, row_bytes);
                    std::memcpy(dv + (size_t)i * row_bytes, L.vhost + cell * row_bytes, row_bytes);
                  }
                }
              }
              ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kKvShortReady, a, c)]));
            }
            for (uint32_t r = 0; r < R; r++) {
              for (uint32_t ti = 0; ti < kv_tiles_; ti++) {
                const uint32_t t0 = ti * kKvTileTokens;
                const bool active = r < nruns && runs[r].n > PROMPT_SHORT_RUN && t0 < runs[r].pos0;
                if (active) {
                  if (prev_done[ti % 2]) wait_kv(prev_done[ti % 2]);
                  const uint32_t t1 = std::min(runs[r].pos0, t0 + kKvTileTokens);
                  const uint32_t slot = runs[r].slot;
                  uint8_t *dk = p_kv_tile_k_[d][ti % 2], *dv = p_kv_tile_v_[d][ti % 2];
                  for (uint32_t pos = t0; pos < t1;) {
                    const uint32_t lp = pos / KV_PAGE_CELLS;
                    const uint32_t page = ptab_host_[(size_t)slot * npp_ + lp];
                    uint32_t pages = 1;
                    while (pos + (pages + 1) * KV_PAGE_CELLS <= t1 &&
                           ptab_host_[(size_t)slot * npp_ + lp + pages] == page + pages)
                      pages++;
                    const uint32_t cells = std::min<uint32_t>(pages * KV_PAGE_CELLS, t1 - pos);
                    const uint64_t off = (uint64_t)(pos - t0) * row_bytes;
                    const uint64_t src_off = kv_cell(page, 0) * row_bytes;
                    const uint64_t bytes = (uint64_t)cells * row_bytes;
                    std::memcpy(dk + off, L.khost + src_off, bytes);
                    std::memcpy(dv + off, L.vhost + src_off, bytes);
                    pos += cells;
                  }
                  ZE_CHECK(zeEventHostSignal((*pevents_)[pev_kv_tile(false, a, r, ti, c)]));
                  prev_done[ti % 2] = (*pevents_)[pev_kv_tile(true, a, r, ti, c)];
                } else {
                  ZE_CHECK(zeEventHostSignal((*pevents_)[pev_kv_tile(false, a, r, ti, c)]));
                }
              }
            }
          }
        } catch (...) {
          kv_err[d] = std::current_exception();
          signal_kv_card(d);
        }
      });
    }
  }
  // The n-gram rows, read while the cards run layer 0; they wait for the event just before layer 1 (ADR-0015). A
  // chunk the last one named as next has its rows already, read during that run, since a gather can outlast layer 0
  // (docs/measurements/MEASUREMENTS.md#2026-10-17-ngram-ahead).
  const PromptRun &q0 = runs[0];
  const bool ahead = nruns == 1 && ahead_.valid && ahead_.slot == q0.slot && ahead_.pos0 == q0.pos0 &&
                     ahead_.p1 == q0.p1 && ahead_.p2 == q0.p2 && ahead_.tokens.size() == n &&
                     std::equal(q0.tokens, q0.tokens + n, ahead_.tokens.begin());
  ahead_.valid = false;
  const float *rows = ahead ? ahead_.rows.data() : pngram_;
  if (!ahead)
    for (uint32_t r = 0; r < nruns; r++)
      ngram_->gather_many(runs[r].tokens, runs[r].n, runs[r].p1, runs[r].p2, pngram_ + (size_t)row0[r] * shape_.embd);
  pool_->run(n, [&](uint64_t t) {
    const uint32_t E = shape_.embd;
    for (uint32_t i = 0; i < E; i++) pngram16_[t * E + i] = bf16_bits(rows[t * E + i]);
  });
  ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kNgram, 0, 0)]));
  ngram_signaled = true;
  // The next chunk's rows, on a thread of its own while the host waits for the cards; it ends before this call does,
  // so the n-gram cache has one user at a time.
  std::thread gather_next;
  bool gathered = false;
  struct Join {
    std::thread &t;
    ~Join() {
      if (t.joinable()) t.join();
    }
  } join{gather_next};
  if (next && next_n > 0 && next_n <= tmax_) {
    ahead_.slot = q0.slot;
    ahead_.pos0 = q0.pos0 + n;
    ahead_.p1 = q0.tokens[n - 1];
    ahead_.p2 = n >= 2 ? q0.tokens[n - 2] : q0.p1;
    ahead_.tokens.assign(next, next + next_n);
    ahead_.rows.resize((size_t)tmax_ * shape_.embd);
    gather_next = std::thread([this, &gathered] {
      try {  // a failed read is the next chunk's to report, when it reads its rows itself
        ngram_->gather_many(ahead_.tokens.data(), (uint32_t)ahead_.tokens.size(), ahead_.p1, ahead_.p2,
                            ahead_.rows.data());
        gathered = true;
      } catch (...) {
      }
    });
  }
  if (rare) rare_experts(next_cpu);
  for (auto &x : fetchers) x.join();
  for (auto &e : fetch_err)
    if (e) std::rethrow_exception(e);
  for (auto &x : kv_workers) x.join();
  for (auto &e : kv_err)
    if (e) std::rethrow_exception(e);
  drain();
  if (gather_next.joinable()) {
    gather_next.join();
    ahead_.valid = gathered;
  }
  const uint32_t last_w = last_width();
  std::vector<std::vector<Candidate>> out(nruns);
  for (uint32_t r = 0; r < nruns; r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < last_w; c++) {
      const size_t base = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates;
      for (uint32_t i = 0; i < top_n_[c * STEP_MAX_ROWS + r]; i++) o.push_back({(int32_t)top_idx_[base + i], top_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

std::vector<uint32_t> Runtime::routing_counts() const {
  std::vector<uint32_t> v(banks_->experts(), 0);
  for (uint32_t g = 0; g < ngroups(); g++) {
    const Card &card = group_card(g, 0);
    const PromptCard *P = card.pc.get();
    if (!P || !P->prof) continue;
    const size_t off = banks_->offsets()[card.l0];
    const size_t n = banks_->offsets()[card.l1] - off;
    card.up->copy(v.data() + off, P->prof + off, n * 4);
    card.up->synchronize();
  }
  return v;
}

std::vector<TraceRow> Runtime::prompt_trace(uint32_t c) const {
  const PromptCard &P = *cards_.at(c)->pc;
  auto it = P.trace.find(P.last);
  if (it == P.trace.end()) return {};
  return trace_rows(*P.lists.at(P.last), it->second, rt_->cards()[c]);
}

std::vector<TraceRow> Runtime::step_trace(uint32_t c) const {
  const Card &card = *cards_.at(c);
  auto it = card.trace.find(last_width_);
  if (it == card.trace.end()) return {};
  return trace_rows(*card.lists.at(last_width_), it->second, rt_->cards()[c]);
}

}  // namespace engine::qwen_family
