#include "models/nemochonk/model.h"
#include "models/nemochonk/rows.h"
#include "models/nemochonk/vision.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "api/candidates.h"
#include "api/drafter.h"
#include "load/safetensors.h"
#include "load/routing.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/kernel_layout.h"
#include "models/shared/trace.h"
#include "models/shared/expert_movement.h"
#include "models/shared/checkpoints.h"
#include "models/shared/groups.h"
#include "models/shared/placement.h"
#include "models/shared/kv_share_vm.h"
#include "models/shared/kv_stream.h"
#include "models/shared/mtp_drafter.h"
#include "models/shared/mxfp4_head.h"
#include "models/shared/quant_ops.h"
#include "models/nemochonk/checkpoints.h"
#include "models/nemochonk/dflash.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/ffn.h"
#include "models/nemochonk/gdp.h"
#include "models/nemochonk/mqa.h"
#include "models/nemochonk/gemm.h"
#include "models/nemochonk/head.h"
#include "models/nemochonk/mixers.h"
#include "models/nemochonk/migration.h"
#include "models/nemochonk/moe.h"
#include "models/nemochonk/mqa.h"
#include "models/nemochonk/pair.h"
#include "models/nemochonk/parity.h"
#include "models/nemochonk/placement.h"
#include "models/nemochonk/receive.h"
#include "moe_tile.h"

namespace engine::nemochonk {
uint32_t active_cards(uint32_t limit, uint32_t visible, bool) {
  if (limit > kMaxCards) throw std::runtime_error(too_many_cards_error(limit));
  if (limit == kMaxCards && visible > kMaxCards) throw std::runtime_error(too_many_cards_error(visible));
  const uint32_t cards = std::min(limit, visible);
  if (!cards) throw std::runtime_error("Nano needs at least one card");
  return cards;
}

uint64_t expert_budget(uint64_t total, uint64_t allocated, uint64_t cached, uint64_t reserve) {
  if (allocated < cached) throw std::logic_error("Nano cache exceeds device allocations");
  const uint64_t fixed = allocated - cached;
  return total > fixed && total - fixed > reserve ? total - fixed - reserve : 0;
}

namespace {
using Candidates = std::vector<Candidate>;
using Batch = std::vector<Candidates>;
constexpr uint32_t E = Router::E;

[[noreturn]] void unsupported() { throw std::runtime_error("unsupported Nano operation"); }

std::vector<SplitTensor> read_split(std::ifstream &file, uint32_t cards, uint32_t pages) {
  if (pages % cards) throw std::invalid_argument("Nano KV pages must divide evenly across the active cards");
  std::vector<SplitTensor> split;
  if (cards == 2) {
    SplitTensor s;
    while (file >> s.name) {
      if (!(file >> s.rows >> s.row_bytes >> s.stride)) throw std::runtime_error("incomplete Nano split");
      split.push_back(s);
    }
    if (split.empty()) throw std::runtime_error("missing Nano split");
  }
  if (!(file >> std::ws).eof()) throw std::runtime_error("trailing Nano routing profile entries");
  return split;
}

class Nano final : public Model, public NativeDraft, private shared::MtpPasses {
  // Rank-local runtimes borrow one context. Release all child lists before that context.
  std::shared_ptr<ze::Runtime> world;
  std::vector<std::unique_ptr<Nano>> earlier;
  shared::Group group;
  uint32_t start_, end_, classes_, resident_;
  bool verify_, serial_;
  uint64_t layout_;
  uint16_t *transit = nullptr;
  std::map<uint32_t, uint16_t *> tap_rows;
  LoadInfo combined{};
  void foreach_stage(auto f) {
    for (auto &s : earlier) f(*s);
    f(*this);
  }
  const uint32_t V;
  ze::Runtime rt;
  ze::Library lib{rt};
  ze::List list{rt, 0, ze::List::immediate};
  std::optional<ze::List> peer_trace;
  const shared::BankLayout banks_;
  Residency weights;
  std::unique_ptr<Vision> vision_;
  Checkpoints checkpoints;
  Connections hc;
  std::optional<Pair> pair;
  static constexpr size_t kSparseBuckets = 9;
  static_assert((4096u << (kSparseBuckets - 1)) == max_context);
  // Per width, index zero is dense. Sparse lists cover successively doubled context lengths.
  using Recordings = std::array<std::array<std::unique_ptr<Pair>, 1 + kSparseBuckets>, kRows>;
  std::array<Recordings, 2> decode_cache;  // ordinary or windowed
  std::array<Recordings, 4> draft_cache;   // deferred or feedback input, then output bank

  struct ReplaySlot {
    uint32_t run_pos;
    std::unique_ptr<Pair> *entry = nullptr;
    bool sparse = false;
  };

  ReplaySlot replay_slot(Recordings &cache, const StepPlan &batch, uint32_t n, uint32_t pos) const {
    uint32_t last = 0;
    for (uint32_t r = 0; r < n; ++r) last = std::max(last, batch.rows[r].pos);
    auto &entries = cache[n - 1];
    if (last < MQA::budget) return {pos, &entries[0]};
    last = std::max(pos, last);
    uint32_t cap = 4096;
    size_t bucket = 1;
    while (last >= cap && bucket < kSparseBuckets) {
      cap *= 2;
      ++bucket;
    }
    return {std::min(context, cap) - 1, &entries[bucket], true};
  }

  uint32_t decode_rows = 0;
  bool replayed = false;
  Pair *active_pair = nullptr;
  int32_t *host_tokens = nullptr;
  uint32_t *host_counts, *host_ffn_counts;
  uint32_t *host_draft_src = nullptr;
  std::array<uint32_t, Moe::layers> moe_writers{};
  std::optional<Parity> parity;
  Mixers::Backing kv_host_;
  std::optional<Mixers> mixers_;
  std::optional<Moe> moe_;
  std::string pattern;
  uint32_t context, capacity, k;
  struct Slot {
    uint32_t position = 0, pending = 0, row0 = 0;
    bool admitted = false, verification = false;
  };
  std::vector<Slot> slots;
  float routed_scale_;
  unsigned cpu_threads_;
  bool asleep_ = false;
  bool adapt_swaps_ = false, rare_on_cpu_ = false;
  bool share_ = false;
  uint32_t kv_want_ = 0, kv_margin_ = 0, eviction_target_ = 0;
  std::vector<shared::LayerEvict> evictions_;
  std::optional<shared::KvShareVm<ze_physical_mem_handle_t>> vm_share_;
  std::vector<float> use_, prompt_use_;
  std::vector<uint32_t> profile_;
  static constexpr size_t hidden_bytes = E * sizeof(uint16_t);
  struct History {
    std::vector<uint32_t> pages;
    uint32_t valid = 0;
    int32_t valid_token = kNoToken;
    bool captured = false;
  };
  std::vector<History> history;
  bool serve_draft = false;
  std::unique_ptr<Dflash> dflash_;
  std::unique_ptr<Drafter> drafter_;
  std::vector<StepIn> captured;
  StepPlan feedback{};
  uint32_t bank = 0;
  // One shared bank of snapshots until every run of the window commits.
  uint32_t verifying = 0;
  // Admission and release hold the engine mutex; forwards run without it. Never
  // call back into the engine while holding this lock, even between snapshots.
  std::mutex audit_mutex;
  std::vector<Mixers::StateHash> audit_before;
  std::unique_lock<std::mutex> audit_lock() {
    if (audit_before.empty() && history.empty() && !dflash_ && !resident_) return {};
    return std::unique_lock<std::mutex>(audit_mutex);
  }

  static bool active(uint32_t slot, uint32_t actor, const StepPlan *batch) {
    if (batch)
      for (uint32_t r = 0; r < batch->nrows; ++r)
        if (batch->rows[r].slot == slot) return true;
    return slot == actor;
  }

  void snapshot(uint32_t actor, const StepPlan *batch = nullptr) {
    for (uint32_t i = 0; i < audit_before.size(); ++i) {
      const auto &s = slots[i];
      if (!active(i, actor, batch) && s.admitted) audit_before[i] = mixers_->state_hash(i, s.position + s.pending);
    }
  }

  void check(uint32_t actor, const char *op, uint32_t pos = 0, uint32_t rows = 0, const StepPlan *batch = nullptr) {
    for (uint32_t i = 0; i < audit_before.size(); ++i) {
      const auto &s = slots[i];
      if (active(i, actor, batch) || !s.admitted) continue;
      const auto &a = audit_before[i];
      const auto b = mixers_->state_hash(i, s.position + s.pending);
      const bool ok = a.gdp == b.gdp && a.pages == b.pages && a.page_bytes == b.page_bytes;
      std::fprintf(stderr,
                   "NANO_AUDIT_STATE op=%s slot=%u pos=%u rows=%u peer=%u tokens=%u gdp_bytes=%zu page_bytes=%zu "
                   "gdp_before=%016" PRIx64 " gdp_after=%016" PRIx64 " pages_before=%016" PRIx64
                   " pages_after=%016" PRIx64 " ok=%d\n",
                   op, actor, pos, rows, i, s.position + s.pending, mixers_->checkpoint_bytes(), b.page_bytes,
                   a.gdp, b.gdp, a.pages, b.pages, int(ok));
      if (!ok) throw std::runtime_error("Nano peer state changed during " + std::string(op));
    }
  }
  LoadInfo load;
  StepStats stats;
  std::bitset<72> missed;
  struct Lane : HeadBuffers<E>, Receives {
    uint16_t *residual = nullptr, *shortcut = nullptr, *block = nullptr, *sum = nullptr;
    uint16_t *target = nullptr, *deferred = nullptr, *draft_hidden[2]{};
    uint8_t *draft_head = nullptr, *draft_a8 = nullptr;
    uint32_t *ids = nullptr, *counts = nullptr, *ffn_counts = nullptr, *one = nullptr;
    uint32_t *indices = nullptr, *got = nullptr;
    float *logits = nullptr, *values = nullptr, *partial = nullptr;
    FFN::Scratch scratch{};
    std::vector<void *> device_ptrs;
    bool lib_peer_flag = false;
    void release_device(ze::Runtime &rt) {
      for (void *p : device_ptrs) rt.release(p, "Nano lane device buffer");
      device_ptrs.clear();
      residual = shortcut = block = sum = target = deferred = nullptr;
      draft_hidden[0] = draft_hidden[1] = nullptr;
      collapsed = norm = nullptr;
      draft_head = draft_a8 = nullptr;
      ids = counts = ffn_counts = one = nullptr;
      logits = partial = nullptr;
      scratch = {};
      if (rt.ncards() == 2 && lib_peer_flag) remote = nullptr;
      if (lib_peer_flag) embedding = nullptr;
    }
  };
  std::array<Lane, 2> lanes{};
  std::ofstream trace, full, predictions, times;
  std::vector<char> staging;
  bool bench = false;
  uint32_t trace_pos = UINT32_MAX;
  static constexpr size_t max_launches = 16384;
  uint64_t *trace_ticks = nullptr;
  bool time_kernels = false;
  std::array<shared::KernelTrace, kMaxCards> prompt_traces, step_traces;

  void begin_trace(bool prompt) {
    if (time_kernels)
      for (auto &trace : prompt ? prompt_traces : step_traces) trace.by_name.clear();
  }
  uint64_t *pair_ticks = nullptr;

  template <class F>
  void record(F f) {
    for (uint32_t c = 0; c < rt.ncards(); ++c) {
      auto connection = hc;
      connection.card = c;
      f(active_pair ? active_pair->list(c) : list, lanes[c], connection);
    }
  }

  // Both lists must be submitted before either side waits for its peer.
  void flush() {
    if (pair) {
      pair->run();
      pair->begin();
    } else {
      list.synchronize();
    }
  }

  void dump(std::ofstream &out, const void *src, size_t bytes) {
    if (!out.is_open()) return;
    staging.resize(bytes);
    list.copy(staging.data(), src, bytes);
    list.synchronize();
    out.write(staging.data(), bytes);
  }

  void collect_candidates(uint32_t rows, bool capture, Batch &out) {
    for (uint32_t r = 0; r < rows; ++r) {
      auto &result = out.emplace_back();
      for (uint32_t c = 0; c < rt.ncards(); ++c) {
        auto &d = lanes[c];
        if (!d.got[r] || d.got[r] > k) throw std::runtime_error("invalid Nano candidate count");
        for (uint32_t i = 0; i < d.got[r]; ++i)
          result.push_back({int32_t(d.indices[r * k + i]), d.values[r * k + i]});
      }
      merge_candidates(result, k);
      if (capture && predictions.is_open())
        predictions.write(reinterpret_cast<const char *>(&result.front().token), sizeof(int32_t));
    }
  }

  struct ChainTimes {
    std::chrono::steady_clock::time_point start;
    double record = 0, submit = 0, service = 0, await = 0;
  };
  void head(uint32_t row, uint32_t rows, bool capture, ChainTimes *chain, Batch &out, bool normalized = false,
            bool keep_closed = false, bool use_draft_head = false, uint32_t first = 0) {
    const uint32_t width = V / rt.ncards();
    const bool save = capture && full.is_open();
    if (save) staging.resize(size_t(rows) * V * sizeof(float));
    record([&](ze::List &q, Lane &d, const Connections &h) {
      const uint32_t c = h.card;
      auto *logits = d.logits + size_t(first) * width;
      if (!normalized)
        h.read(q, rows, d.residual + size_t(row) * 3 * E, "wide_residual_readout", "norm", d.collapsed, d.norm);
      const auto *count = chain || rows > 1 ? d.counts : d.one;
      const void *none = nullptr;
      const auto *input = d.input(q, row, rows, normalized);
      if (use_draft_head && d.draft_head) {
        shared::mxfp4_head::launch_from_bf16(q, lib, c, d.draft_head, width, E, input, d.draft_a8, rows, logits);
      } else {
        q.launch(lib.get(c, "common_r8", "mv_xmx_bf16_ks"),
                 {h.trunk().at("output.weight"), width, E, E, input,
                  count, logits, width, 0u, 1.f, 4u, none, width, none},
                 (width + 15u) / 16u, 1, 1, 64);
      }
      q.launch(lib.get(c, "common_r8", "topk_rows"),
               {logits, width, width, k, c * width, count, d.indices, d.values, d.got}, rows, 1, 1, 1024);
      if (save)
        q.copy_rows(staging.data() + c * width * sizeof(float), V * sizeof(float), logits,
                    width * sizeof(float), width * sizeof(float), rows);
    });
    using Clock = std::chrono::steady_clock;
    if (chain) {
      using Ms = std::chrono::duration<double, std::milli>;
      auto &p = *active_pair;
      const auto recorded = Clock::now();
      p.submit();
      const auto submitted = Clock::now();
      chain->await = moe_->service(p);
      const auto serviced = Clock::now();
      p.wait();
      if (!keep_closed) p.begin();
      chain->record = Ms(recorded - chain->start).count();
      chain->submit = Ms(submitted - recorded).count();
      chain->service = Ms(serviced - submitted).count();
    } else if (keep_closed) {
      active_pair->run();
    } else {
      flush();
    }
    if (save) full.write(staging.data(), staging.size());
    auto *profile = PairProfile::active;
    const auto start = profile ? Clock::now() : Clock::time_point{};
    collect_candidates(rows, capture, out);
    if (profile) profile->merge_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  void validate(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n, bool decode = false) const {
    const auto &s = slots.at(slot);
    if (!tokens || !n || n > (decode ? kRows : capacity) || s.pending || pos != s.position || n > context - pos)
      throw std::invalid_argument("invalid Nano position or length");
    if (!history.empty()) writable(slot, pos ? pos - 1 : 0, pos + n);
    for (uint32_t i = 0; i < n; ++i)
      if (uint32_t(tokens[i]) >= V) throw std::invalid_argument("invalid Nano token");
  }

  void forward(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n, StepInput input, Batch &result,
               const StepPlan *batch = nullptr, const PromptRun *run = nullptr) {
    snapshot(slot, batch);
    foreach_stage([&](Nano &stage) {
      if (batch) {
        for (uint32_t r = 0; r < n; ++r)
          stage.mixers_->kvs_claim(batch->rows[r].slot, batch->rows[r].pos, 1);
      } else {
        stage.mixers_->kvs_claim(slot, pos, n);
      }
    });
    for (auto &stage : earlier) {
      stage->stats = {};
      stage->missed.reset();
      stage->compute(slot, pos, tokens, n, input, result, batch, run, *this);
      stats.misses += stage->stats.misses;
      missed |= stage->missed;
    }
    compute(slot, pos, tokens, n, input, result, batch, run, *this);
    check(slot, input == StepInput::decode ? "decode" : "prompt", pos, n, batch);
  }

  // Regular lists borrow both sources through submission. Replay reads the same addresses.
  void prepare_counts(uint32_t n) {
    FFN::set_counts(n, host_counts, host_ffn_counts);
  }

  void place_images(uint32_t slot, uint32_t pos, uint32_t n, uint32_t streams, Nano &owner) {
    const auto copy = [&](size_t offset, const uint16_t *rows, size_t bytes) {
      record([&](ze::List &q, Lane &d, const Connections &) { q.copy(d.residual + offset, rows, bytes); });
    };
    owner.vision_->place(slot, pos, n, streams, owner.history.empty() || streams == 1, copy);
  }

  void embed(const int32_t *tokens, uint32_t n, uint32_t streams) {
    record([&](ze::List &q, Lane &d, const Connections &h) {
      q.copy(d.counts, host_counts, (n + 7) / 8 * sizeof(uint32_t));
      q.copy(d.ffn_counts, host_ffn_counts, FFN::tile_count(n) * sizeof(uint32_t));
      q.copy(d.ids, tokens, n * 4);
      if (!active_pair) {
        auto local = h;
        local.streams = streams;
        return local.embed(q, n, d.ids, d.residual);
      }
      const uint32_t c = h.card;
      q.launch(lib.get(c, "common_r8", "hc_embed_bf16"),
               {h.trunk().at("tok_embeddings.weight"), d.ids, E / 2, 1u, d.collapsed}, E / 128, n, 1, 64);
      active_pair->exchange(c, 0, lanes[1 - c].embedding, d.collapsed, size_t(n) * E);
      q.launch(lib.get(c, "common_r8", "hc_embed_pair"),
               {c ? d.embedding : d.collapsed, c ? d.collapsed : d.embedding, E, streams, d.residual},
               E * streams / 64, n, 1, 64);
    });
  }

  void compute(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n, StepInput input, Batch &result,
               const StepPlan *batch, const PromptRun *run, Nano &owner) {
    const bool prompt = input != StepInput::decode;
    // A local writer keeps decode arithmetic even when the prompt pass captures its readouts.
    const bool local_prompt = prompt && !(run && run->writer && owner.earlier.empty());
    decode_rows = 0;
    replayed = false;
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    std::optional<ze::ListProfile> profile;
    const bool detail = bench && slot == 0 && pos == trace_pos;
    if (bench || time_kernels) profile.emplace(detail || time_kernels ? trace_ticks : nullptr, max_launches);
    auto collect = [&] {
      if (!time_kernels) return;
      auto &traces = prompt ? owner.prompt_traces : owner.step_traces;
      for (size_t i = 0; i < profile->launches.size(); ++i) {
        const auto &op = profile->launches[i];
        traces[group.devs[op.card]].add(op.name, profile->ticks + 2 * i, rt.cards()[op.card]);
      }
    };
    std::optional<PairProfile> split;
    if (pair_ticks && !prompt) {
      split.emplace(pair_ticks);
      pair->begin();
    }
    MoeTimes total;
    double moe_ms = 0, moe_wait_ms = 0, gdp_ms = 0, mqa_ms = 0, dense_ms = 0;
    const auto start = bench ? Clock::now() : Clock::time_point{};
    Pair *chain = pair && !prompt && owner.earlier.empty() && !kv_host_.staged() ? &*pair : nullptr;
    ChainTimes timing{start};
    uint32_t round = 1, routed = 0;
    std::array<uint32_t, Moe::layers> writers{};
    auto account = [&](uint32_t i, const MoeTimes &t) {
      if (bench) total += t;
      if (!prompt && (t.host || t.disk)) {
        stats.misses += t.host + t.disk;
        missed.set(i);
      }
      if (times.is_open())
        times << pos << '\t' << i << '\t' << n << '\t' << t.gpu << '\t' << t.host << '\t' << t.disk << '\t'
              << t.disk_bytes << '\t' << t.gpu_ms << '\t' << t.cpu_ms << '\t' << t.read_ms << '\t' << t.wait_ms
              << '\t' << t.overlap_ms << '\t' << t.join_ms << '\t' << t.wall_ms << '\t' << t.read_overlap_ms << '\t'
              << t.staged_host << '\t' << t.staged_disk << '\t' << t.copy_bytes << '\t' << t.copy_ms << '\t'
              << t.read_copy_overlap_ms << '\t' << t.stage_wait_ms << '\t' << t.staged_gpu_ms << '\n';
    };
    const bool use_cache = chain && batch && !trace.is_open() && !parity && !detail && !time_kernels &&
                           !times.is_open() && !split;
    const auto cached = use_cache ? replay_slot(decode_cache[batch->window ? 1 : 0], *batch, n, pos) : ReplaySlot{pos};
    std::unique_ptr<Pair> recording;
    prepare_counts(n);
    if (use_cache) {
      std::copy_n(tokens, n, host_tokens);
      if (auto &slot_pair = *cached.entry) {
        if (!history.empty() || dflash_) {
          for (uint32_t i = 0; i < n; ++i)
            captured.push_back({batch->rows[i].slot, batch->rows[i].pos, tokens[i]});
        }
        mixers_->prepare_decode(n, *batch);
        moe_->prepare_decode(n, bench);
        const auto recorded = Clock::now();
        slot_pair->replay_submit();
        const auto submitted = Clock::now();
        timing.await = moe_->service(*slot_pair);
        const auto serviced = Clock::now();
        slot_pair->wait();
        replayed = true;
        decode_rows = n;
        timing.record = Ms(recorded - timing.start).count();
        timing.submit = Ms(submitted - recorded).count();
        timing.service = Ms(serviced - submitted).count();
        collect_candidates(n, true, result);
        for (uint32_t j = 0; j < Moe::layers; ++j) account(moe_writers[j], moe_->result(j));
        stats.layers_missed = uint32_t(missed.count());
        if (!bench) return;
        const double wall_ms = Ms(Clock::now() - start).count();
        moe_ms = total.wall_ms;
        std::fprintf(stderr, "NANO_CHAIN pos=%u slot=%u record_ms=%.6f submit_ms=%.6f service_ms=%.6f "
                             "await_ms=%.6f requests=%u rounds=%u rows=%u window=%u\n",
                     pos, slot, timing.record, timing.submit, timing.service, timing.await, Moe::layers,
                     cached.sparse ? Moe::rounds : 73u, n, batch->window);
        std::fprintf(stderr,
                     "NANO_BENCH pos=%u slot=%u rows=%u prompt=0 wall_ms=%.6f non_moe_ms=%.6f (gdp=0.0 mqa=0.0 dense=0.0) moe_ms=%.6f "
                     "host_wait_ms=%.6f moe_host_wait_ms=0.000000 waits=%zu traced=0 launches=0 dropped=0 "
                     "gpu=%u host=%u disk=%u gpu_bytes=%" PRIu64 " host_bytes=%" PRIu64 " disk_bytes=%" PRIu64
                     " gpu_ms=%.6f cpu_ms=%.6f read_ms=%.6f wait_ms=%.6f overlap_ms=%.6f read_overlap_ms=%.6f "
                     "join_ms=%.6f moe_wall_ms=%.6f\n",
                     pos, slot, n, wall_ms, wall_ms - moe_ms, moe_ms, profile->wait_ms, profile->waits,
                     total.gpu, total.host, total.disk, total.gpu_bytes, total.host_bytes, total.disk_bytes,
                     total.gpu_ms, total.cpu_ms, total.read_ms, total.wait_ms, total.overlap_ms,
                     total.read_overlap_ms, total.join_ms, total.wall_ms);
        return;
      }
      // Keep an incomplete list private until its first submission has finished successfully.
      recording = std::make_unique<Pair>(rt, lib, Moe::rounds);
      recording->begin();
      active_pair = recording.get();
      chain = active_pair;
    }
    struct RestorePair {
      Pair *&active;
      Pair *saved;
      ~RestorePair() { active = saved; }
    } restore_pair{active_pair, pair ? &*pair : nullptr};
    auto &a = lanes[0];
    auto &b = lanes[1];
    const size_t bytes = size_t(n) * 3 * E * 2;
    if (start_ == 0) {
      embed(use_cache ? host_tokens : tokens, n, 3);
      if (prompt && owner.vision_) place_images(slot, pos, n, 3, owner);
    } else {
      record([&](ze::List &q, Lane &d, const Connections &h) {
        q.copy(d.counts, host_counts, (n + 7) / 8 * sizeof(uint32_t));
        q.copy(d.ffn_counts, host_ffn_counts, FFN::tile_count(n) * sizeof(uint32_t));
        q.copy(d.residual, owner.transit, bytes);
        if (dflash_)
          for (const auto &[layer, rows] : tap_rows)
            dflash_->capture(q, h.card, layer, rows, n, uint32_t(captured.size()));
      });
    }
    // The chain and the local shortcut use separate inputs for routing and the shared FFN.
    const bool separate_norms = chain || !pair;
    const bool fuse = !trace.is_open() && !parity;
    const bool prefetch = prompt && pair && !chain && !parity && moe_->can_prefetch();
    std::optional<Moe::Shortcut> shortcut;
    auto in_moe = [&](auto fn) {
      const double waited = bench ? profile->wait_ms : 0;
      const auto before = bench ? Clock::now() : Clock::time_point{};
      if (split) split->moe = true;
      fn();
      if (split) split->moe = false;
      if (bench) {
        moe_ms += Ms(Clock::now() - before).count();
        moe_wait_ms += profile->wait_ms - waited;
      }
    };
    bool norm_ready = false, moe_norm_ready = false, moe_ffn_ready = false;
    for (uint32_t i = start_; i < end_; ++i) {
      if (detail) profile->group = int(i);
      const char tag = pattern[i];
      const bool routed_next = i + 1 < end_ && pattern[i + 1] == 'E';
      const uint32_t layer = i - (tag == 'E');
      const auto base = "layers." + std::to_string(layer) + (tag == '-' || tag == 'E' ? ".ffn" : ".attention");
      // The shortcut gate reads the residual before the preceding mixer overwrites it.
      if (tag == 'E' && chain) {
        writers.at(routed) = i;
        moe_->record(*chain, round++, routed++, layer, {a.shortcut, a.residual, a.sum, a.block},
                   {b.shortcut, b.residual, b.sum, b.block}, parity ? parity->force(n) : nullptr,
                   bench || times.is_open(), n, moe_norm_ready, moe_ffn_ready);
        moe_norm_ready = false;
        moe_ffn_ready = false;
        if (parity) parity->routes(list, *moe_, n, nullptr, chain);
      } else if (tag == 'E') {
        flush();
        MoeTimes t;
        in_moe([&] {
          if (pair)
            t = moe_->run_pair(layer, n, a.shortcut, b.shortcut, a.residual, b.residual, a.sum, b.sum, a.block, b.block,
                               parity ? parity->force(n) : nullptr, prompt);
          else
            t = moe_->complete(std::move(shortcut.value()), a.residual, a.sum, a.block, moe_ffn_ready);
        });
        moe_ffn_ready = false;
        if (parity) parity->routes(list, *moe_, n, peer_trace ? &*peer_trace : nullptr);
        account(i, t);
      } else {
        const auto before_nm = bench ? Clock::now() : Clock::time_point{};
        const bool prefetch_moe = routed_next && prefetch;
        record([&](ze::List &q, Lane &d, const Connections &h) {
          if (prefetch_moe) {
            moe_->prefetch_gate(q, h.card, i, n, d.residual, moe_norm_ready);
          } else if (pair && routed_next && !moe_norm_ready) {
            q.copy(d.shortcut, d.residual, bytes);
          }
          if (!norm_ready)
            h.read(q, n, d.residual, base + "_connection.reader", base + "_norm", nullptr, d.norm);
          if (tag == '*' && owner.dflash_) {
            if (dflash_)
              dflash_->capture(q, h.card, i, d.norm, n, uint32_t(captured.size()));
            else if (!h.card && owner.tap_rows.contains(i))
              q.copy(owner.tap_rows.at(i), d.norm, size_t(n) * hidden_bytes);
          }
          if (tag != '-') return;
          FFN dense{lib, weights, h.card};
          if (!pair) return dense.record(q, i, false, n, d.counts, d.norm, d.scratch, d.block);
          if (lib.peer_access() && (n <= 8 || (prompt && d.scratch.peer_prompt(n)))) {
            dense.record_partial(q, i, false, n, d.counts, d.norm, d.scratch, d.partial, lanes[1 - h.card].remote);
            active_pair->reduce_y2(h.card, chain ? round : 0, d.partial, d.remote, d.block, n * E);
          } else {
            dense.record_partial(q, i, false, n, d.counts, d.norm, d.scratch, d.partial);
            active_pair->reduce(h.card, chain ? round : 0, d.partial, d.remote, lanes[1 - h.card].remote, d.block, n * E);
          }
        });
        norm_ready = false;
        if (chain && tag == '-') ++round;
        if (tag != '-') {
          if (!chain) flush();
          if (prefetch_moe) moe_->prefetch_stage(i, n);
          if (!pair && routed_next)
            in_moe([&] {
              const auto *forced = parity ? parity->force(n) : nullptr;
              shortcut.emplace(moe_->route(i, n, a.residual, forced, local_prompt, moe_norm_ready));
            });
          if (!chain) moe_norm_ready = false;
          const auto before_mix = bench ? Clock::now() : Clock::time_point{};
          if (parity && tag == '*') parity->capture(*mixers_, pos, n, batch);
          if (pair) {
            mixers_->run_pair(i, cached.run_pos, n, prompt, a.norm, b.norm, a.block, b.block, slot, chain, &round, batch);
          }
          else
            mixers_->run(i, pos, n, local_prompt, a.norm, a.block, nullptr, slot, batch);
          if (parity && tag == '*') parity->cells(pos, n, chain, batch);
          if (bench) (tag == '*' ? mqa_ms : gdp_ms) += Ms(Clock::now() - before_mix).count();
        } else if (bench && !chain) {
          flush();
          dense_ms += Ms(Clock::now() - before_nm).count();
        }
      }
      if (fuse && i + 1 < end_ && !routed_next) {
        const char next_tag = pattern[i + 1];
        const auto next_base = "layers." + std::to_string(i + 1) + (next_tag == '-' ? ".ffn" : ".attention");
        const bool fuse_moe = (separate_norms || prefetch) && i + 2 < end_ && pattern[i + 2] == 'E';
        const auto moe_prefix = fuse_moe ? layer_prefix(i + 1) : std::string{};
        record([&](ze::List &q, Lane &d, const Connections &h) {
          if (fuse_moe) {
            h.write_read(q, n, d.residual, base + "_connection.writer", d.block,
                         next_base + "_connection.reader", next_base + "_norm", d.norm,
                         moe_prefix + "shortcut_moe_reader", moe_prefix + "shortcut_moe_pre_norm",
                         separate_norms ? moe_->shortcut_norm_buf(h.card) : moe_->norm_buf(h.card));
          } else {
            h.write_read(q, n, d.residual, base + "_connection.writer", d.block,
                         next_base + "_connection.reader", next_base + "_norm", d.norm);
          }
        });
        norm_ready = true;
        moe_norm_ready = fuse_moe;
      } else if (fuse && routed_next && separate_norms) {
        const auto moe_prefix = layer_prefix(i);
        record([&](ze::List &q, Lane &d, const Connections &h) {
          h.write_read(q, n, d.residual, base + "_connection.writer", d.block,
                       moe_prefix + "ffn_connection.reader", moe_prefix + "ffn_norm", moe_->norm_buf(h.card));
        });
        moe_ffn_ready = true;
      } else {
        record([&](ze::List &q, Lane &d, const Connections &h) {
          h.write(q, n, d.residual, base + "_connection.writer", d.block);
        });
      }
      if (trace.is_open() && chain) {
        std::vector<char> both(2 * bytes);
        chain->list(0).copy(both.data(), a.residual, bytes);
        chain->list(1).copy(both.data() + bytes, b.residual, bytes);
        chain->after([this, both = std::move(both), bytes, i] {
          if (std::memcmp(both.data(), both.data() + bytes, bytes))
            throw std::runtime_error("Nano residual replicas differ at " + std::to_string(i));
          trace.write(both.data(), bytes);
        });
      } else if (trace.is_open()) {
        if (pair) flush();
        dump(trace, a.residual, bytes);
        if (pair) {
          std::vector<char> peer(bytes);
          pair->list(1).copy(peer.data(), b.residual, bytes);
          flush();
          if (peer != staging) throw std::runtime_error("Nano residual replicas differ at " + std::to_string(i));
        }
      }
    }
    if (this != &owner) {
      // The next group consumes one replica. Both ranks must finish reading the previous boundary first.
      flush();
      list.copy(owner.transit, a.residual, bytes);
      list.synchronize();
      collect();
      return;
    }
    if (detail) profile->group = int(pattern.size());
    if (chain && (routed != Moe::layers || round > Moe::rounds)) throw std::runtime_error("invalid Nano schedule");
    // The prompt head normally collapses only the last row. Capture every shifted
    // pair's source while the three target streams are still live.
    const bool capture = !history.empty() || dflash_;
    if (capture) {
      const auto offset = captured.size();
      for (uint32_t i = 0; i < n; ++i)
        captured.push_back({batch ? batch->rows[i].slot : slot, batch ? batch->rows[i].pos : pos + i, tokens[i]});
      record([&](ze::List &q, Lane &d, const Connections &h) {
        h.read(q, n, d.residual, "wide_residual_readout", "norm", d.collapsed, d.norm);
        if (dflash_)
          dflash_->capture(q, h.card, (uint32_t)pattern.size(), d.norm, n, uint32_t(offset));
        else
          q.copy(d.target + offset * E, d.norm, n * hidden_bytes);
      });
    }
    if (chain)
      head(0, n, true, &timing, result, capture, use_cache);
    else if (prompt)
      prompt_head(input, n, result, [&](uint32_t r) { head(r, 1, true, nullptr, result, capture); },
                  [&] { flush(); }, run != nullptr);
    else {
      // A serial verifier still owns a row of the full head buffer per writer.
      const uint32_t first = history.empty() ? 0 : uint32_t(result.size());
      head(0, n, true, nullptr, result, capture, false, false, first);
      decode_rows = first + n;
    }
    for (uint32_t j = 0; j < routed; ++j) account(writers[j], moe_->result(j));
    if (recording) *cached.entry = std::move(recording);
    if (chain) decode_rows = n;
    if (parity) {
      if (batch) {
        for (uint32_t r = 0; r < n; ++r) parity->states(*mixers_, batch->rows[r].slot);
      } else {
        parity->states(*mixers_, slot);
      }
    }
    stats.layers_missed = uint32_t(missed.count());
    collect();
    if (!bench) return;
    const double wall_ms = Ms(Clock::now() - start).count();
    if (chain) {
      moe_ms = total.wall_ms;
      std::fprintf(stderr, "NANO_CHAIN pos=%u slot=%u record_ms=%.6f submit_ms=%.6f service_ms=%.6f "
                           "await_ms=%.6f requests=%u rounds=%u rows=%u window=%u\n",
                   pos, slot, timing.record, timing.submit, timing.service, timing.await, routed, round, n,
                   batch ? batch->window : 0u);
    }
    if (split) {
      std::fprintf(stderr, "NANO_MERGE pos=%u slot=%u merge_ms=%.6f\n", pos, slot, split->merge_ms);
      for (auto [c, ts] : split->exchanges) {
        auto &lane = split->lanes[c];
        const auto mask = rt.cards()[c].timestamp_mask;
        lane.send += (ts[1] - ts[0]) & mask;
        lane.peer += (ts[2] - ts[1]) & mask;
      }
      for (unsigned c = 0; c < 2; ++c) {
        const auto &lane = split->lanes[c];
        const auto &dev = rt.cards()[c];
        const double ms = 1000. / dev.timer_hz;
        std::fprintf(stderr,
                     "NANO_PAIR pos=%u slot=%u card=%u pci=%s other_ms=%.6f routed_ms=%.6f expert_ms=%.6f "
                     "send_ms=%.6f peer_ms=%.6f rounds=%zu fence_ms=%.6f syncs=%zu join_ms=%.6f\n",
                     pos, slot, c, dev.pci.c_str(), lane.other * ms, lane.routed * ms, lane.expert_ms,
                     lane.send * ms, lane.peer * ms, split->exchanges.size() / 2, profile->card_wait_ms[c],
                     profile->card_waits[c], lane.join_ms);
      }
      split.reset();
      pair->begin();
    }
    std::fprintf(stderr,
                 "NANO_BENCH pos=%u slot=%u rows=%u prompt=%d wall_ms=%.6f non_moe_ms=%.6f (gdp=%.1f mqa=%.1f dense=%.1f) moe_ms=%.6f "
                 "host_wait_ms=%.6f moe_host_wait_ms=%.6f waits=%zu traced=%d launches=%zu dropped=%zu "
                 "gpu=%u host=%u disk=%u gpu_bytes=%" PRIu64 " host_bytes=%" PRIu64 " disk_bytes=%" PRIu64
                 " gpu_ms=%.6f cpu_ms=%.6f read_ms=%.6f wait_ms=%.6f overlap_ms=%.6f read_overlap_ms=%.6f "
                 "join_ms=%.6f moe_wall_ms=%.6f\n",
                 pos, slot, n, int(prompt), wall_ms, wall_ms - moe_ms, gdp_ms, mqa_ms, dense_ms, moe_ms,
                 profile->wait_ms, moe_wait_ms, profile->waits, int(detail), profile->launches.size(), profile->dropped,
                 total.gpu, total.host, total.disk, total.gpu_bytes, total.host_bytes, total.disk_bytes, total.gpu_ms,
                 total.cpu_ms, total.read_ms, total.wait_ms, total.overlap_ms, total.read_overlap_ms, total.join_ms,
                 total.wall_ms);
    if (detail) {
      trace_pos = UINT32_MAX;
      const auto &card = rt.cards()[0];
      for (size_t j = 0; j < profile->launches.size(); ++j) {
        const auto &launch = profile->launches[j];
        const auto *pair = profile->ticks + 2 * j;
        const double us = 1e6 * ((pair[1] - pair[0]) & card.timestamp_mask) / card.timer_hz;
        std::fprintf(stderr, "NANO_KERNEL pos=%u slot=%u launch=%zu index=%d kernel=%s us=%.6f\n",
                     pos, slot, j, launch.group, launch.name.c_str(), us);
      }
    }
  }

  // Live calls gather normalized inputs into d.norm. Only the independent
  // residual replay imports three host streams and records intermediate products.
  Batch draft_pass(const int32_t *next, uint32_t pos, uint32_t n, const StepPlan *batch,
                   uint32_t slot, bool replay = false, const uint16_t *target = nullptr, uint32_t depth = 0,
                   bool history_only = false, const uint32_t *src = nullptr, uint32_t output_row = 0) {
    const bool prompt = (!batch && !depth) || history_only;
    auto &a = lanes[0];
    auto &b = lanes[1];
    const size_t bytes = size_t(n) * E * 2;
    prepare_counts(n);
    std::unique_ptr<Pair> recording;
    if (!prompt) {
      decode_rows = 0;
      replayed = false;
    }
    const uint32_t variant = (src ? 2u : 0u) + bank;
    const bool use_draft_cache = !prompt && !replay && !kv_host_.staged() && batch && pair.has_value() && host_draft_src &&
                                 !trace.is_open() && !parity;
    const auto cached = use_draft_cache ? replay_slot(draft_cache[variant], *batch, n, pos) : ReplaySlot{pos};
    if (use_draft_cache) {
      std::copy_n(next, n, host_tokens);
      for (uint32_t i = 0; i < n; ++i) host_draft_src[i] = src ? src[i] : batch->rows[i].slot;
      if (auto &slot_pair = *cached.entry) {
        mixers_->prepare_decode(n, *batch);
        moe_->prepare_draft(n);
        slot_pair->replay_submit();
        slot_pair->wait();
        decode_rows = n;
        replayed = true;
        Batch out;
        collect_candidates(n, true, out);
        return out;
      }
      recording = std::make_unique<Pair>(rt, lib, 6u);
      recording->begin();
      active_pair = recording.get();
    }
    struct RestorePair {
      Pair *&active;
      Pair *saved;
      ~RestorePair() { active = saved; }
    } restore_pair{active_pair, pair ? &*pair : nullptr};
    if (use_draft_cache) {
      record([&](ze::List &q, Lane &d, const Connections &h) {
        auto *table = src ? d.draft_hidden[bank ^ 1] : d.deferred;
        q.launch(lib.get(h.card, "common_r8", "hc_embed_bf16"),
                 {table, host_draft_src, E, 1u, d.norm}, E / 64, n, 1, 64);
      });
    }
    embed(use_draft_cache ? host_tokens : next, n, 1);
    if (prompt && !batch && !replay && vision_) place_images(slot, pos + 1, n, 1, *this);
    record([&](ze::List &q, Lane &d, const Connections &h) {
      if (target) {
        q.copy(d.shortcut, target, 3 * bytes);
        h.read(q, n, d.shortcut, "wide_residual_readout", "norm", d.collapsed, d.norm);
      } else if (replay) {
        // Only the target has three streams. The previous draft already includes mtp_norm.
        q.copy(d.norm, d.draft_hidden[(depth - 1) % 2], bytes);
      }
      if (!pair) {
        h.rms(q, n, d.residual, "mtp_norm_e", d.block);
        h.rms(q, n, d.norm, "mtp_norm_h", d.collapsed);
        const auto *w = reinterpret_cast<const uint16_t *>(h.trunk().at("mtp_linear.weight"));
        for (uint32_t r = 0; r < n; r += 8) {
          const uint32_t live = std::min(8u, n - r);
          const uint32_t at = replay ? r * E : 0;
          for (uint32_t i = 0; i < 2; ++i) {
            const auto *x = (i ? d.collapsed : d.block) + r * E;
            const auto mv = kernel_layout::select_mv_xmx(lib.arch(0), E, E, 4u);
            q.launch(lib.get(0, "common_r8", mv.entry),
                     {w + i * E, E, E, 2 * E, x, d.counts + r / 8, (i ? d.remote : d.partial) + at,
                      E, 0u, 1.f, E, mv.ksplit, nullptr}, mv.groups_n(E), 1, 1, mv.local_x);
          }
          q.launch(lib.get(0, "common_r8", "sum_pair_bf16_v4"),
                   {d.partial + at, d.remote + at, d.shortcut + r * E}, live * E / 256, 1, 1, 64);
        }
        if (!replay) h.rms(q, n, d.shortcut, "mtp_layers.0.attention_norm", d.norm);
        return;
      }
      // Row-parallel [embedding | hidden]. Each side normalizes only its own half.
      if (h.card)
        h.rms(q, n, d.norm, "mtp_norm_h", d.block);
      else
        h.rms(q, n, d.residual, "mtp_norm_e", d.block);
      float *direct = nullptr;
      if (n <= kRows && !replay) {
        // Match the four K partitions used for the same pair in a full prompt.
        if (lib.peer_access()) direct = lanes[1 - h.card].remote;
        const void *none = nullptr;
        q.launch(lib.get(h.card, "common_r8", "mv_xmx_bf16_ks"),
                 {h.trunk().at("mtp_linear.weight"), E, E, E, d.block, d.counts, d.partial, E, 0u, 1.f, 4u,
                   none, E, direct}, E / 16, 1, 1, 64);
      } else {
        const auto mv = kernel_layout::select_mv_xmx(lib.arch(h.card), E, E, 4u);
        const void *none = nullptr;
        for (uint32_t r = 0; r < n; r += 8)
          q.launch(lib.get(h.card, "common_r8", mv.entry),
                   {h.trunk().at("mtp_linear.weight"), E, E, E, d.block + r * E, d.counts + r / 8,
                    d.partial + r * E, E, 0u, 1.f, E, mv.ksplit, none}, mv.groups_n(E), 1, 1, mv.local_x);
      }
      if (direct)
        active_pair->reduce_y2(h.card, 1, d.partial, d.remote, d.shortcut, n * E);
      else
        active_pair->reduce(h.card, 1, d.partial, d.remote, lanes[1 - h.card].remote, d.shortcut, n * E);
      if (!replay) h.rms(q, n, d.shortcut, "mtp_layers.0.attention_norm", d.norm);
    });
    const bool chained_draft = !prompt && !replay && !kv_host_.staged() && batch && pair.has_value();
    if (!chained_draft) flush();
    if (replay) {
      dump(trace, a.residual, bytes);
      dump(trace, a.norm, bytes);
      dump(trace, a.block, bytes);
      dump(trace, a.remote, bytes * 2);
      dump(trace, a.partial, bytes * 2);
      dump(trace, a.shortcut, bytes);
      if (pair) {
        ze::List peer(rt, 1, ze::List::immediate);
        staging.resize(bytes);
        peer.copy(staging.data(), b.block, bytes);
        peer.synchronize();
        trace.write(staging.data(), bytes);
      } else {
        dump(trace, a.collapsed, bytes);
      }
      record([&](ze::List &q, Lane &d, const Connections &h) {
        h.rms(q, n, d.shortcut, "mtp_layers.0.attention_norm", d.norm);
      });
      flush();
    }
    if (prompt && !replay) {
      if (history_only && batch)
        mixers_->store_history_batch(*batch, a.norm, b.norm);
      else
        mixers_->store_history(slot, pos, n, a.norm, b.norm);
      return {};
    }
    std::vector<uint32_t> cells;
    std::vector<float> scores;
    if (replay) {
      dump(trace, a.norm, bytes);
      cells.resize(size_t(n) * 2048);
      if (pos + n > 2048) scores.resize(size_t(n) * (pos + n));
      mixers_->capture_cells(cells.data(), scores.empty() ? nullptr : scores.data());
    }
    uint32_t round = 2;
    if (chained_draft) {
      mixers_->run_pair(draft_layer, cached.run_pos, n, false, a.norm, b.norm, a.block, b.block, slot, active_pair, &round, batch);
    } else {
      const auto *plan = kv_host_.staged() ? nullptr : batch;
      if (pair)
        mixers_->run_pair(draft_layer, pos, n, prompt, a.norm, b.norm, a.block, b.block, slot, nullptr, nullptr, plan);
      else
        mixers_->run(draft_layer, pos, n, prompt, a.norm, a.block, nullptr, slot, plan);
    }
    if (replay) {
      trace.write(reinterpret_cast<const char *>(cells.data()), cells.size() * 4);
      if (!scores.empty()) trace.write(reinterpret_cast<const char *>(scores.data()), scores.size() * 4);
      dump(trace, a.block, bytes);
    }
    auto add = [&](bool final) {
      record([&](ze::List &q, Lane &d, const Connections &h) {
        q.launch(lib.get(h.card, "router_bf16", "route_add"),
                 {final ? d.residual : d.shortcut, d.block, final ? d.collapsed : d.residual},
                 n * E / 128, 1, 1, 128);
        if (final) {
          h.rms(q, n, d.collapsed, "mtp_norm", d.norm);
          if (!prompt) q.copy(d.draft_hidden[replay ? depth % 2 : bank] + output_row * E, d.norm, bytes);
        }
      });
      if (!chained_draft && (replay || !final)) flush();
    };
    add(false);
    if (replay) dump(trace, a.residual, bytes);
    MoeTimes t{};
    if (chained_draft) {
      moe_->record_draft(*active_pair, round++, {a.shortcut, a.residual, a.sum, a.block},
                       {b.shortcut, b.residual, b.sum, b.block}, n);
    } else {
      t = pair ? moe_->run_pair(draft_layer, n, a.shortcut, b.shortcut, a.residual, b.residual,
                                a.sum, b.sum, a.block, b.block, nullptr, prompt)
               : moe_->run(draft_layer, n, a.shortcut, a.residual, a.sum, a.block, nullptr, prompt);
      if (t.gpu != n * Router::used || t.host || t.disk) throw std::runtime_error("draft route coverage");
    }
    if (replay) {
      const auto gate = moe_->selected();
      const auto m = moe_->products();
      dump(trace, m.shortcut, bytes);
      dump(trace, m.shared_input, bytes);
      dump(trace, gate.logits, n * Router::experts * 4);
      dump(trace, gate.ids, n * Router::used * 4);
      dump(trace, gate.weights, n * Router::used * 4);
      dump(trace, m.down, bytes / 4);
      dump(trace, a.sum, bytes / 4);
      dump(trace, m.latent, bytes / 4);
      dump(trace, m.up, bytes);
      dump(trace, m.shared, bytes);
      dump(trace, a.block, bytes);
    }
    add(true);
    if (replay) {
      dump(trace, a.collapsed, bytes);
      dump(trace, a.norm, bytes);
      if (pair) {
        ze::List peer(rt, 1, ze::List::immediate);
        std::vector<char> replica(bytes);
        peer.copy(replica.data(), b.norm, bytes);
        peer.synchronize();
        if (replica != staging) throw std::runtime_error("draft replicas differ");
      }
      std::fprintf(stderr, "draft pos=%u rows=%u gpu=%u host=%u disk=%u device_B=%zu,%zu\n",
                   pos, n, t.gpu, t.host, t.disk, size_t(rt.device_bytes(0)), pair ? size_t(rt.device_bytes(1)) : 0);
    }
    if (prompt) return {};
    Batch out;
    head(0, n, true, nullptr, out, true, use_draft_cache, !replay, output_row);
    if (recording) *cached.entry = std::move(recording);
    decode_rows = output_row + n;
    return out;
  }

  // A shifted pair can write the last cell of a full prefix page. Require
  // copy-on-write there too, before issuing any target or draft commands.
  void writable(uint32_t slot, uint32_t first, uint32_t end) const {
    const auto &pages = history.at(slot).pages;
    if (end > context || end > pages.size() * KV_PAGE_CELLS)
      throw std::invalid_argument("unmapped Nano history");
    for (uint32_t i = first / KV_PAGE_CELLS; i * KV_PAGE_CELLS < end; ++i)
      for (const auto &other : history)
        if (&other.pages != &pages && std::find(other.pages.begin(), other.pages.end(), pages[i]) != other.pages.end())
          throw std::invalid_argument("shared Nano write page");
  }

  void begin_capture() {
    if (history.empty() && !dflash_) return;
    for (auto &h : history) h.captured = false;
    captured.clear();
    feedback = {};
  }

  // The checkpoint frontier is always one pair behind the target. Rebuild
  // from actual inputs even if a proposal previously populated these cells.
  void publish(const CommitRun &r) {
    if (history.empty()) return;
    auto &h = history[r.slot];
    const uint32_t carry =
        (r.pos0 != 0) && !(h.valid == r.pos0 && h.valid_token == captured[r.row0].token);
    const auto count = r.n - 1 + carry;
    record([&](ze::List &q, Lane &d, const Connections &) {
      auto *tail = d.deferred + size_t(r.slot) * E;
      auto *src = d.target + size_t(r.row0) * E;
      if (carry) q.copy(d.norm, tail, hidden_bytes);
      if (r.n > 1) q.copy(d.norm + carry * E, src, (r.n - 1) * hidden_bytes);
      q.copy(tail, src + (r.n - 1) * E, hidden_bytes);
    });
    if (count) {
      std::vector<int32_t> next(count);
      for (uint32_t i = 0; i < count; ++i) next[i] = captured[r.row0 + 1 - carry + i].token;
      draft_pass(next.data(), r.pos0 - carry, count, nullptr, r.slot);
    } else {
      flush();
    }
    h.valid = r.pos0 + r.n - 1;
    h.valid_token = kNoToken;
    h.captured = true;
  }

  void publish_runs(const CommitRun *runs, uint32_t n) {
    if (history.empty()) return;
    if (kv_host_.staged() || n == 1) {
      for (uint32_t i = 0; i < n; ++i) publish(runs[i]);
      return;
    }
    StepPlan plan{};
    std::array<int32_t, kRows> next{};
    std::array<uint32_t, kRows> carries{};
    uint32_t total = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      const auto &h = history[r.slot];
      carries[i] = (r.pos0 != 0) && !(h.valid == r.pos0 && h.valid_token == captured[r.row0].token);
    }
    record([&](ze::List &q, Lane &d, const Connections &) {
      uint32_t out_idx = 0;
      for (uint32_t i = 0; i < n; ++i) {
        const auto &r = runs[i];
        const uint32_t carry = carries[i];
        const uint32_t count = r.n - 1 + carry;
        auto *tail = d.deferred + size_t(r.slot) * E;
        auto *src = d.target + size_t(r.row0) * E;
        if (carry) q.copy(d.norm + size_t(out_idx) * E, tail, hidden_bytes);
        if (r.n > 1) q.copy(d.norm + size_t(out_idx + carry) * E, src, (r.n - 1) * hidden_bytes);
        q.copy(tail, src + (r.n - 1) * E, hidden_bytes);
        out_idx += count;
      }
    });
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      const uint32_t carry = carries[i];
      const uint32_t count = r.n - 1 + carry;
      for (uint32_t k = 0; k < count; ++k) {
        const int32_t tok = captured[r.row0 + 1 - carry + k].token;
        next[total] = tok;
        plan.rows[total++] = {r.slot, r.pos0 - carry + k, uint32_t(tok), 0u};
      }
    }
    plan.nrows = total;
    if (total) {
      draft_pass(next.data(), 0, total, &plan, 0, false, nullptr, 0, true);
    } else {
      flush();
    }
    for (uint32_t i = 0; i < n; ++i) {
      auto &h = history[runs[i].slot];
      h.valid = runs[i].pos0 + runs[i].n - 1;
      h.valid_token = kNoToken;
      h.captured = true;
    }
  }

  Batch predict(const StepIn *rows, uint32_t n, const uint32_t *src) {
    StepPlan plan{};
    plan.nrows = n;
    plan.step = src ? feedback.step + 1 : 1;
    std::array<int32_t, kRows> tokens;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = rows[i];
      writable(r.slot, r.pos, r.pos + 1);
      plan.rows[i] = {r.slot, r.pos, uint32_t(r.token), STEP_ROW_LOGITS};
      tokens[i] = r.token;
    }
    if (kv_host_.staged()) {
      bank ^= 1;
      Batch out;
      for (uint32_t i = 0; i < n; ++i) {
        record([&](ze::List &q, Lane &d, const Connections &) {
          const auto *input = src ? d.draft_hidden[bank ^ 1] + src[i] * E : d.deferred + size_t(rows[i].slot) * E;
          q.copy(d.norm, input, hidden_bytes);
        });
        StepPlan single{};
        single.nrows = 1;
        single.rows[0] = plan.rows[i];
        auto result = draft_pass(tokens.data() + i, rows[i].pos, 1, &single, rows[i].slot,
                                 false, nullptr, 0, false, src, i);
        out.push_back(std::move(result.front()));
      }
      feedback = plan;
      return out;
    }
    const bool cached = pair.has_value() && host_draft_src && !trace.is_open() && !parity;
    if (!cached) {
      record([&](ze::List &q, Lane &d, const Connections &) {
        for (uint32_t i = 0; i < n; ++i) {
          auto *input = src ? d.draft_hidden[bank] + src[i] * E : d.deferred + size_t(rows[i].slot) * E;
          q.copy(d.norm + i * E, input, hidden_bytes);
        }
      });
    }
    bank ^= 1;
    auto out = draft_pass(tokens.data(), rows[0].pos, n, &plan, rows[0].slot, false, nullptr, 0, false, src);
    feedback = plan;
    return out;
  }

  Batch catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep, const uint32_t *from,
                uint32_t offset) {
    if (history.empty() || !rows || !n || n > kRows || keep.size() > n)
      throw std::invalid_argument("invalid Nano catch-up");
    std::array<StepIn, kRows> writers;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = rows[i];
      const auto &s = slots.at(r.slot);
      const auto &h = history[r.slot];
      const auto source = from ? from[i] : offset + i;
      const auto &actual = captured.at(source);
      if (!h.captured || s.pending || r.slot != actual.slot || r.pos != actual.pos || r.pos >= s.position ||
          uint32_t(r.token) >= V || (r.pos + 1 < s.position && r.token != captured.at(source + 1).token))
        throw std::invalid_argument("invalid Nano shifted pair");
      for (uint32_t j = 0; j < i; ++j)
        if (rows[j].slot == r.slot && rows[j].pos == r.pos) throw std::invalid_argument("duplicate Nano pair");
      if (r.pos + 1 == s.position) writable(r.slot, r.pos, s.position);
    }
    for (size_t j = 0; j < keep.size(); ++j) {
      const auto i = keep[j];
      if (i >= n || rows[i].pos + 1 != slots[rows[i].slot].position ||
          std::find(keep.begin(), keep.begin() + j, i) != keep.begin() + j)
        throw std::invalid_argument("invalid Nano draft writer");
      writers[j] = rows[i];
    }
    // publish() already filled every nonterminal pair, including prompt
    // rows outside the scheduler's eight-row tail. Batch all non-kept terminal rows.
    StepPlan hist_plan{};
    std::array<int32_t, kRows> hist_toks{};
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = rows[i];
      if (r.pos + 1 != slots[r.slot].position) continue;
      if (std::find(keep.begin(), keep.end(), i) == keep.end()) {
        hist_toks[hist_plan.nrows] = r.token;
        hist_plan.rows[hist_plan.nrows++] = {r.slot, r.pos, uint32_t(r.token), 0u};
      }
      history[r.slot].valid = r.pos + 1;
      history[r.slot].valid_token = r.token;
    }
    if (hist_plan.nrows) {
      record([&](ze::List &q, Lane &d, const Connections &) {
        for (uint32_t j = 0; j < hist_plan.nrows; ++j)
          q.copy(d.norm + size_t(j) * E, d.deferred + size_t(hist_plan.rows[j].slot) * E, hidden_bytes);
      });
      if (hist_plan.nrows == 1)
        draft_pass(hist_toks.data(), hist_plan.rows[0].pos, 1, nullptr, hist_plan.rows[0].slot);
      else
        draft_pass(hist_toks.data(), 0, hist_plan.nrows, &hist_plan, 0, false, nullptr, 0, true);
    }
    feedback = {};
    return keep.empty() ? Batch{} : predict(writers.data(), uint32_t(keep.size()), nullptr);
  }

 public:
  Candidates draft(const uint16_t *target, const int32_t *next, uint32_t pos, uint32_t n, uint32_t depth) {
    if (!trace.is_open() || !n || n > capacity || (depth && n != 1)) unsupported();
    auto result = draft_pass(next, pos, n, nullptr, 0, true, target, depth);
    return depth ? std::move(result.front()) : Candidates{};
  }

  Batch replay(const uint16_t *residual, const int32_t *tokens, uint32_t rows, std::vector<uint8_t> *cells) {
    if (history.empty() || !residual || !tokens || rows < 2 || rows > context - 2 || rows - 1 > capacity)
      throw std::invalid_argument("invalid Nano replay span");
    if (cells) writable(0, 0, rows + 2);
    for (uint32_t i = 0; i <= rows; ++i)
      if (uint32_t(tokens[i]) >= V) throw std::invalid_argument("invalid draft input token");
    draft(residual, tokens + 1, 0, rows - 1, 0);
    Batch result;
    int32_t next = tokens[rows];
    for (uint32_t depth = 1; depth <= 3; ++depth) {
      const auto *target = depth == 1 ? residual + size_t(rows - 1) * 3 * E : nullptr;
      result.push_back(draft(target, &next, rows + depth - 2, 1, depth));
      if (cells && depth == 1) {
        cells->clear();
        mixers_->state_hash(0, rows, cells, true);
      }
      next = result.back().at(0).token;
    }
    return result;
  }

  struct Transition {
    Nano &source;
    Migration &move;
    std::vector<ResidentView> old{};
    std::vector<std::unique_ptr<Rebind>> copies{};
    uint32_t pages = 0;
    shared::Recycle reuse{};
    void prepare();
    Weights descriptors();
    std::vector<LayerPlan> placement();
    void migrate(Nano &model);
  };
  Json params_;
  Options options_;
  std::unique_ptr<Model> replace(Migration &move) override;

  Nano(const Json &params, const Options &o, const Weights &w, const std::vector<LayerPlan> &plan,
       std::span<const SplitTensor> split, bool draft, std::shared_ptr<ze::Runtime> parent,
       const std::vector<shared::Group> &groups, shared::Group g, uint32_t start, uint32_t end,
       std::shared_ptr<ExpertArena> arena, const shared::BankLayout &banks, Transition *tx)
      : world(std::move(parent)), group(g), start_(start), end_(end), classes_(shared::page_classes_of(groups)),
        resident_(o.kv_resident), verify_(draft || !o.draft_dir.empty()), serial_(!o.prompt_chunk),
        layout_(shared::checkpoint_layout_of(groups)), V(w.shape.vocab_size), rt(*world, g.devs.data(), g.w),
        banks_(banks), weights(rt, w, plan, split, o.anon_arena && o.hugetlb_arena,
                !resident_ && o.share_kv && o.adapt_swaps && o.experts_per_layer < 0,
                std::move(arena), banks_, g.ff_cut,
                tx ? tx->source.weights.reader().handles() : DirectReader::Handles{}, true),
        checkpoints{weights.host_pool(), o.checkpoint_huge_bytes, o.huge_fallback_bytes},
        hc{lib,
           weights,
           0,
           E,
           3,
           float(params.at("norm_eps").number),
           float(params.at("residual").at("wide_residual").at("retention").at("max_forget").number)},
        pattern(w.shape.pattern),
        context(o.max_ctx),
        capacity(std::max<uint32_t>(o.prompt_chunk, kRows)),
        k(o.candidates),
        slots(o.slots),
        routed_scale_(float(params.at("moe").at("routed_scale").number)),
        cpu_threads_(o.cpu_threads),
        opt_kv_pages_(o.kv_pages),
        reserve_bytes_(o.reserve_bytes) {
    if (end_ == pattern.size()) {
      params_ = params;
      options_ = o;
    }
    load.cards = rt.ncards();
    for (uint32_t c = 0; c < load.cards; ++c) {
      card_vram_[c] = o.card_memory(rt.cards()[c].memory, g.devs[c]);
      if (tx) tx->move.drain.track(rt, c, card_vram_[c], o.reserve_bytes);
    }
    adapt_swaps_ = o.adapt_swaps;
    share_ = weights.vm_backed();
    rare_on_cpu_ = o.rare_on_cpu && rt.ncards() == 1;
    if (o.profile_routing) profile_.resize(banks_.experts());
    if (adapt_swaps_) {
      use_.assign(banks_.experts(), 0.0f);
      prompt_use_.assign(banks_.experts(), 0.0f);
    }
    const size_t rows = HeadBuffers<E>::padded_rows(capacity);
    const size_t tiles = FFN::tile_count(rows);
    host_counts = static_cast<uint32_t *>(rt.alloc_host((rows / 8 + tiles) * sizeof(uint32_t)));
    host_ffn_counts = host_counts + rows / 8;
    if (load.cards == 2) {
      host_tokens = static_cast<int32_t *>(rt.alloc_host(kRows * sizeof(int32_t)));
      host_draft_src = static_cast<uint32_t *>(rt.alloc_host(kRows * sizeof(uint32_t)));
    }
    for (size_t i = 0; i < banks_.target().size(); ++i) moe_writers.at(i) = banks_.target()[i].layer + 1;
    if (!weights.draft_experts.empty()) history.resize(o.slots);
    serve_draft = end_ == pattern.size() && !o.draft_dir.empty();
  }

  void bind(const Options &o, const std::vector<LayerPlan> &plan, bool draft, Transition *tx) {
    const auto &g = group;
    Rebind *copy = nullptr;
    if (tx) {
      auto &p = tx->copies.emplace_back(std::make_unique<Rebind>(tx->move.drain, tx->old, rt, weights, tx->reuse));
      copy = p.get();
      if (load.cards == 2 && lib.peer_access()) {
        const size_t rows = HeadBuffers<E>::padded_rows(capacity);
        for (uint32_t c = 0; c < 2; ++c) {
          auto &lane = lanes[c];
          lane.block = static_cast<uint16_t *>(rt.alloc_usm(c, rows * E * sizeof(uint16_t)));
          lane.device_ptrs.push_back(lane.block);
          tx->move.drain.transfer.exchange(*copy->uploads[c], lane.block);
        }
      }
    }
    rt.begin_binding();
    weights.bind(rt, copy);
    if (serve_draft && !draft) {
      dflash_ = std::make_unique<Dflash>(rt, lib, weights, o, pattern, E, V,
                                         tx ? tx->source.dflash_.get() : nullptr,
                                         tx ? &tx->move.drain : nullptr);
      drafter_ = std::make_unique<shared::DflashDrafter>(*dflash_, o.slots, o.max_ctx, V, dflash_->taps(),
                                                         shared::DfFeature::attention_input, 0.5, dflash_->window());
    } else if (serve_draft) {
      // Nano::publish() already fills non-terminal prompt pairs, and mapped pages bound each slot.
      shared::MtpPolicy policy{};
      policy.default_tokens = 3;
      policy.max_tokens = 3;
      policy.max_rows = kRows;
      policy.chain_reserve = 0;
      policy.prompt_terminal_only = true;
      policy.use_slot_end = true;
      drafter_ = std::make_unique<shared::MtpDrafter>(static_cast<shared::MtpPasses &>(*this), o.slots, o.max_ctx, V,
                                                      policy);
    }
    if (auto *dir = std::getenv("NANO_TRACE_DIR"); dir && end_ == pattern.size()) {
      if (auto *mode = std::getenv("NANO_PARITY")) parity.emplace(dir, mode);
      for (auto *f : {&trace, &full, &predictions}) f->exceptions(std::ios::badbit | std::ios::failbit);
      trace.open(std::filesystem::path(dir) / "residuals.bin", std::ios::binary);
      full.open(std::filesystem::path(dir) / "logits.bin", std::ios::binary);
      predictions.open(std::filesystem::path(dir) / "greedy.bin", std::ios::binary);
    }
    allocate_device(true, tx);
    if (pair && parity) peer_trace.emplace(rt, 1, ze::List::immediate);
    rt.end_binding();
    load.vocab = V;
    load.arena_anon = true;
    if (end_ == pattern.size()) weights.report_huge_pages(load);
    // The draft bank is fixed. Only target experts can move to the host or disk.
    for (const auto &p : plan) {
      if (!p.owned) continue;
      load.experts_per_layer += p.gpu;
      load.arena_bytes += p.host * Experts::slot_bytes;
      floor_slots_ += p.gpu;
    }
    uint32_t gpu = 0, host = 0;
    for (uint32_t i = g.l0; i < g.l1; ++i)
      for (const auto &e : weights.row(i)) {
        gpu += e.tier == Tier::gpu;
        host += e.tier == Tier::host;
      }
    for (uint32_t c = 0; c < load.cards; ++c) {
      const uint32_t keys = GDP::heads / g.w, q = MQA::H / g.w;
      const uint32_t vocab = end_ == pattern.size() ? V / g.w : 0;
      const uint32_t f = c ? weights.parts.cut : 0;
      load.placement[c] = {g.g, c, start_, end_, f, f + weights.parts.width(c), c * keys, (c + 1) * keys,
                           c * q, (c + 1) * q, 0, 1, c * vocab, (c + 1) * vocab,
                           g.w == 2 && lib.peer_access(), gpu, gpu * weights.parts.bytes(c), host * weights.parts.bytes(c)};
      load.expert_budget[c] = expert_budget(card_vram_[c], load.device_bytes[c], floor_slots_ * weights.parts.bytes(c), o.reserve_bytes);
    }
    load.experts_per_layer /= g.l1 - g.l0;
    if (const auto *flag = std::getenv("NANO_AUDIT_STATE"); flag && std::strcmp(flag, "1") == 0)
      audit_before.resize(o.slots);
    if (const auto *flag = std::getenv("NANO_BENCH")) bench = std::strcmp(flag, "1") == 0;
    if (const auto *p = std::getenv("NANO_PAIR_BENCH"); bench && pair && p && std::strcmp(p, "1") == 0)
      pair_ticks = static_cast<uint64_t *>(rt.alloc_host(PairProfile::capacity * sizeof(uint64_t)));
    if (const auto *p = std::getenv("NANO_TRACE_POS"); bench && p) {
      const auto *end = p + std::strlen(p);
      const auto parsed = std::from_chars(p, end, trace_pos);
      if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid NANO_TRACE_POS");
    }
    time_kernels = o.trace;
    if (time_kernels || trace_pos != UINT32_MAX)
      trace_ticks = static_cast<uint64_t *>(rt.alloc_host(2 * max_launches * sizeof(uint64_t)));
    if (auto *path = std::getenv("NANO_TIMES")) {
      times.exceptions(std::ios::badbit | std::ios::failbit);
      times.open(path);
      times << "pos\tlayer\trows\tgpu\thost\tdisk\tdisk_bytes\tgpu_ms\tcpu_ms\tread_ms\twait_ms\toverlap_ms\tjoin_ms"
               "\twall_ms\tread_overlap_ms\tstaged_host\tstaged_disk\tcopy_bytes\tcopy_ms\tread_copy_overlap_ms"
               "\tstage_wait_ms\tstaged_gpu_ms\n"
            << std::setprecision(12);
    }
  }
  void flush_vm() {
    if (!vm_share_) return;
    const uint32_t blk = uint32_t(vm_share_->blk);
    const uint32_t own = vm_share_->own_pages();
    vm_share_->remapper.run(own, 0, false, [&](const shared::VmOp<ze_physical_mem_handle_t> &op) {
      if (op.block) rt.vm_map(op.va, blk, op.block);
      else rt.vm_unmap(op.va, blk);
    });
  }
  uint32_t refill_from_spare(uint32_t max_refills, bool seed_cold = false, bool host_only = false) {
    if (!vm_share_ || !max_refills) return 0;
    const auto tables = weights.swap_tables();
    std::vector<std::vector<uint32_t>> uncached_buf(Moe::layers);
    std::vector<std::span<const uint32_t>> uncached(Moe::layers);
    for (uint32_t i = group.l0; i < group.l1; ++i) {
      for (uint32_t e = 0; e < tables.spans[i].size(); ++e)
        if (tables.spans[i][e] < 0) uncached_buf[i].push_back(e);
      // A new disk slot may still have been resident in the old graph.
      if (host_only)
        std::erase_if(uncached_buf[i], [&](uint32_t e) { return weights.row(i)[e].tier == Tier::disk; });
      uncached[i] = uncached_buf[i];
    }
    std::vector<float> scores;
    std::span<const float> use_view = use_;
    if (seed_cold) {
      scores.assign(banks_.experts(), 0.0f);
      for (uint32_t i = group.l0; i < group.l1; ++i) {
        const auto order = weights.order(i);
        auto row = banks_.range(i).row(std::span(scores));
        for (uint32_t rank = 0; rank < row.size(); ++rank) {
          const auto id = order.empty() ? rank : order[rank];
          row[id] = float(row.size() - rank);
        }
      }
      use_view = scores;
    }
    const auto refills = vm_share_->plan_refills(use_view, tables.spans, uncached, max_refills);
    if (refills.empty()) return 0;
    moe_->finish_swaps(0);  // The refill must retire an arena address, not a temporary move buffer.
    for (const auto &rf : refills) vm_share_->map_cache_for_slot(rf.layer, rf.slot);
    flush_vm();
    const auto count = uint32_t(refills.size());
    moe_->prepare_refills(refills);
    if (seed_cold) moe_->finish_swaps(count);
    return count;
  }
  void require_awake() const {
    if (asleep_) throw std::runtime_error("Nano is asleep");
    if (moe_) moe_->require_valid();
    for (const auto &stage : earlier) stage->require_awake();
  }
  void release_graph() {
    decode_cache = {};
    draft_cache = {};
    pair.reset();
    active_pair = nullptr;
    moe_.reset();
    vm_share_.reset();
    mixers_.reset();
    for (uint32_t c = 0; c < load.cards; ++c) lanes[c].release_device(rt);
    if (dflash_) dflash_->release_device();
    weights.release_device(rt);
  }
  void release_device() {
    release_graph();
    for (uint32_t c = 0; c < load.cards; ++c) rt.free_card(c);
    if (vision_) vision_->clear();
    for (auto &s : slots) s = {};
    for (auto &h : history) h = {};
    captured.clear();
    feedback = {};
    verifying = 0;
    decode_rows = 0;
    replayed = false;
    asleep_ = true;
  }
  void allocate_device(bool first, Transition *tx = nullptr) {
    if (!first && dflash_) dflash_->reload_device();
    const size_t rows = HeadBuffers<E>::padded_rows(capacity);
    const size_t tiles = FFN::tile_count(rows);
    const bool peer = lib.peer_access();
    if (load.cards == 2) {
      pair.emplace(rt, lib, Moe::rounds);
      active_pair = &*pair;
    }
    mixers_.emplace(rt, lib, weights, context, std::max<uint32_t>(kRows, capacity), uint32_t(slots.size()),
                    opt_kv_pages_, share_, verify_, resident_, classes_);
    if (!first) mixers_->init_kv_host(kv_host_);
    kv_pages_cached_ = mixers_->kv_pages();
    pages_per_slot_cached_ = mixers_->pages_per_slot();
    moe_.emplace(rt, Router{hc, routed_scale_}, weights, std::max<uint32_t>(kRows, capacity), cpu_threads_, rare_on_cpu_);
    moe_->enable_routing(adapt_swaps_ ? &use_ : nullptr, adapt_swaps_ ? &prompt_use_ : nullptr,
                         profile_.empty() ? nullptr : &profile_);
    if (share_ && !mixers_->vm_kv_specs().empty()) {
      auto &vm = vm_share_.emplace();
      vm.blk = weights.vm_block();
      vm.banks = banks_;
      vm.kv_specs = mixers_->vm_kv_specs();
      vm.slot_bytes.assign(Moe::layers, weights.parts.bytes(0));
      if (group.ff_cut) vm.second_slot = weights.parts.bytes(1);
      vm.cards.resize(load.cards);
      for (uint32_t c = 0; c < load.cards; ++c) {
        vm.cards[c].kv = mixers_->vm_kv_regions(c);
        vm.cards[c].cache = weights.vm_cache_regions(c);
      }
      const uint32_t total_kv = mixers_->kv_pages();
      const size_t spare_n = vm.blocks_needed_for_kv(total_kv);
      for (uint32_t c = 0; c < load.cards; ++c) {
        vm.cards[c].spare.reserve(spare_n);
        for (size_t i = 0; i < spare_n; ++i) vm.cards[c].spare.push_back(rt.vm_create(c, vm.blk));
      }
      vm.remapper.reset(vm.own_pages(), 0);
      kv_want_ = 0;
      kv_margin_ = std::max<uint32_t>(4u, std::min<uint32_t>(64u, total_kv / 8u));
      // Reserve all already-live logical pages first. Only spare blocks may return to experts.
      if (tx && tx->pages) {
        if (vm.own_pages() < tx->pages) vm.grow_kv(tx->pages);
        flush_vm();
        kv_want_ = tx->pages;
      }
      refill_from_spare(banks_.experts(), true, tx != nullptr);
      for (uint32_t c = 0; c < load.cards; ++c) load.device_bytes[c] = rt.device_bytes(c);
    }
    uint32_t single = 1;
    record([&](ze::List &q, Lane &d, const Connections &h) {
      d.lib_peer_flag = peer;
      auto bf = [&](size_t n) {
        auto *p = static_cast<uint16_t *>(rt.alloc_device(h.card, n * 2));
        d.device_ptrs.push_back(p);
        return p;
      };
      auto fp = [&](size_t n) {
        auto *p = static_cast<float *>(rt.alloc_device(h.card, n * 4));
        d.device_ptrs.push_back(p);
        return p;
      };
      auto u32 = [&](size_t n) {
        auto *p = static_cast<uint32_t *>(rt.alloc_device(h.card, n * 4));
        d.device_ptrs.push_back(p);
        return p;
      };
      d.residual = bf(rows * 3 * E);
      d.shortcut = bf(rows * 3 * E);
      d.allocate(capacity, bf);
      if (!weights.draft_experts.empty()) {
        if (!pair) {
          const size_t partial_rows = trace.is_open() ? rows : kRows;
          d.partial = fp(partial_rows * E);
          d.remote = fp(partial_rows * E);
        }
        d.target = bf(rows * E);
        d.deferred = bf(slots.size() * E);
        for (auto &hidden : d.draft_hidden) hidden = bf(kRows * E);
      }
      if (serve_draft && !dflash_) {
        const uint32_t width = V / rt.ncards();
        d.draft_head = static_cast<uint8_t *>(rt.alloc_device(h.card, shared::mxfp4_head::packed_bytes(width, E)));
        d.device_ptrs.push_back(d.draft_head);
        d.draft_a8 = static_cast<uint8_t *>(rt.alloc_device(h.card, kRows * model_ops::a8_bytes(E)));
        d.device_ptrs.push_back(d.draft_a8);
        if (!tx)
          shared::mxfp4_head::build_from_bf16(q, lib, h.card, h.trunk().at("output.weight"), d.draft_head, width, E);
      }
      if (!d.block) {
        if (pair && peer) {
          d.block = static_cast<uint16_t *>(rt.alloc_usm(h.card, rows * E * sizeof(uint16_t)));
          d.device_ptrs.push_back(d.block);
        } else {
          d.block = bf(rows * E);
        }
      }
      d.sum = bf(rows * Router::latent);
      d.ids = u32(rows);
      d.counts = u32(rows / 8);
      d.ffn_counts = u32(tiles);
      d.one = u32(1);
      q.copy(d.one, &single, 4);
      const auto writers = !weights.draft_experts.empty() || dflash_ ? kRows :
                           std::min<uint32_t>(uint32_t(slots.size()), kRows);
      if (first) {
        d.indices = static_cast<uint32_t *>(rt.alloc_host(writers * k * 4));
        d.values = static_cast<float *>(rt.alloc_host(writers * k * 4));
        d.got = static_cast<uint32_t *>(rt.alloc_host(writers * 4));
      }
      const size_t intermediate = FFN::tile * std::max(weights.dense_width, FFN::shared);
      d.scratch = {bf(intermediate), d.ffn_counts};
      if (pair) {
        d.partial = fp(rows * E);
        if (first) {
          d.allocate_receives(rt, h.card, peer, d.block, rows * E);
          if (peer) d.device_ptrs.push_back(d.remote);
        } else if (peer) {
          d.embedding = d.block;
          d.remote = static_cast<float *>(rt.alloc_usm(h.card, rows * E * sizeof(float)));
          d.device_ptrs.push_back(d.remote);
        }
      }
      // A local head can reuse the FFN tile after its last read. Serial NextN
      // keeps earlier logit rows across forwards and needs separate storage.
      const size_t logits = size_t(writers) * V / load.cards;
      d.logits = !pair && weights.draft_experts.empty() && writers > 1 && 2 * logits <= FFN::tile * FFN::shared
                     ? reinterpret_cast<float *>(d.scratch.hidden)
                     : fp(logits);
      load.device_bytes[h.card] = rt.device_bytes(h.card);
    });
    flush();
  }
  ~Nano() override {
    // Only sleep needs free_card(), which can throw. On retirement the
    // rank runtime frees the backing and reports errors before world closes.
    if (!ze::queue_stuck() && !asleep_) release_graph();
  }
  uint32_t opt_kv_pages_ = 0, kv_pages_cached_ = 0, pages_per_slot_cached_ = 0;
  uint64_t reserve_bytes_ = 0;
  uint32_t floor_slots_ = 0;
  std::array<uint64_t, kMaxCards> card_vram_{};
  void connect(std::vector<std::unique_ptr<Nano>> stages, const Options &o, double seconds, Transition *tx) {
    earlier = std::move(stages);
    load.seconds = seconds;
    if (!earlier.empty()) {
      transit = static_cast<uint16_t *>(rt.alloc_host(capacity * 3 * hidden_bytes));
      if (dflash_)
        for (auto layer : dflash_->taps())
          if (layer < start_) tap_rows[layer] = static_cast<uint16_t *>(rt.alloc_host(capacity * hidden_bytes));
    }
    uint64_t host_bytes = 0;
    foreach_stage([&](const Nano &stage) { host_bytes += stage.mixers_->host_bytes(); });
    auto &pool = weights.host_pool();
    auto *slab = shared::init_kv_host(pool, host_bytes, o.kv_huge_bytes, o.huge_fallback_bytes);
    std::array<uint16_t *, 2> pinned{};
    if (slab) {
      const uint64_t bytes = uint64_t(pages_per_slot()) * KV_PAGE_CELLS * (2 * MQA::D + 128) * sizeof(uint16_t);
      if (tx) tx->move.drain.pin(bytes * classes_);
      for (uint32_t c = 0; c < classes_; ++c) pinned[c] = static_cast<uint16_t *>(world->alloc_host(bytes));
      load.kv_huge_bytes = host_bytes;
      load.huge_pages_mapped_bytes = pool.total_mapped_bytes();
    }
    foreach_stage([&](Nano &stage) {
      stage.kv_host_.storage.slab = slab;
      stage.kv_host_.staging = pinned;
      stage.mixers_->init_kv_host(stage.kv_host_);
    });
    if (!o.vision_path.empty()) {
      Nano &first = earlier.empty() ? *this : *earlier.front();
      vision_ = std::make_unique<Vision>(first.rt, first.lib, pool, o, slot_state_bytes(),
                                         tx ? tx->source.vision_.get() : nullptr);
      load.huge_pages_mapped_bytes = pool.total_mapped_bytes();
    }
    update_info();
  }
  void update_info() {
    if (earlier.empty()) return;
    combined = {};
    combined.cards = world->ncards();
    combined.vocab = V;
    combined.seconds = load.seconds;
    combined.arena_anon = true;
    combined.checkpoint_huge_bytes = load.checkpoint_huge_bytes;
    foreach_stage([&](const Nano &s) {
      const auto &l = s.load;
      combined.arena_bytes += l.arena_bytes;
      combined.arena_huge_bytes += l.arena_huge_bytes;
      combined.kv_huge_bytes += l.kv_huge_bytes;
      combined.huge_pages_mapped_bytes += l.huge_pages_mapped_bytes;
      combined.experts_per_layer += s.floor_slots_;
      for (uint32_t r = 0; r < l.cards; ++r) {
        const auto d = s.group.devs[r];
        combined.expert_budget[d] = l.expert_budget[r];
        combined.device_bytes[d] = l.device_bytes[r];
        combined.placement[d] = l.placement[r];
      }
    });
    combined.experts_per_layer /= Moe::layers;
  }
  DecodeReadback decode_readback() {
    if (!decode_rows) throw std::logic_error("missing Nano decode");
    DecodeReadback out{std::vector<float>(size_t(decode_rows) * V), replayed};
    const size_t pitch = V * sizeof(float);
    record([&](ze::List &q, Lane &d, const Connections &h) {
      const auto width = V / rt.ncards();
      const auto bytes = width * sizeof(float);
      q.copy_rows(out.logits.data() + h.card * width, pitch, d.logits, bytes, bytes, decode_rows);
    });
    flush();
    return out;
  }
  std::vector<uint8_t> target_cells(uint32_t slot) {
    std::vector<uint8_t> cells;
    const auto pos = slots.at(slot).position;
    foreach_stage([&](Nano &stage) {
      std::vector<uint8_t> local;
      stage.mixers_->state_hash(slot, pos, &local);
      if (cells.empty()) cells = std::move(local);
      else cells.insert(cells.end(), local.begin(), local.end());
    });
    return cells;
  }
  std::vector<uint8_t> draft_cells(uint32_t slot) {
    std::vector<uint8_t> cells;
    mixers_->state_hash(slot, history.at(slot).valid, &cells, true);
    return cells;
  }
  Batch prompt_runs(const PromptRun *runs, uint32_t n, const int32_t *, uint32_t) override {
    auto lock = audit_lock();
    require_awake();
    begin_trace(true);
    if (!runs || !n || n > PROMPT_MAX_RUNS || verifying) throw std::invalid_argument("invalid Nano prompt batch");
    uint32_t left = capacity;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      if (r.n > left) throw std::invalid_argument("Nano prompt exceeds chunk");
      if (r.writer && r.n != 1) throw std::invalid_argument("invalid Nano writer length");
      for (uint32_t j = 0; j < i; ++j)
        if (runs[j].slot == r.slot) throw std::invalid_argument("duplicate Nano prompt slot");
      validate(r.slot, r.pos0, r.tokens, r.n);
      left -= r.n;
    }
    begin_capture();
    stats = {};
    missed.reset();
    Batch result;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      const auto start = uint32_t(captured.size());
      forward(r.slot, r.pos0, r.tokens, r.n, StepInput::prompt_last, result, nullptr, &r);
      publish({r.n, r.pos0, r.slot, start});
      slots[r.slot].position += r.n;
    }
    return result;
  }
  Batch step(const StepIn *rows, uint32_t n, bool window, StepInput input) override {
    const bool prompt = input != StepInput::decode;
    auto lock = audit_lock();
    require_awake();
    begin_trace(prompt);
    if (!rows || !n || n > kRows) throw std::invalid_argument("invalid Nano step");
    if (verifying) throw std::invalid_argument("uncommitted Nano verification");
    if (window && !prompt && !dflash_ && weights.draft_experts.empty()) unsupported();
    std::array<int32_t, kRows> tokens;
    CommitPlan plan{};
    for (uint32_t i = 0; i < n;) {
      const auto &first = rows[i];
      for (uint32_t j = 0; j < plan.nruns; ++j)
        if (plan.runs[j].slot == first.slot) throw std::invalid_argument("duplicate Nano step slot");
      const uint32_t start = i;
      do {
        if (rows[i].pos != first.pos + (i - start)) throw std::invalid_argument("nonconsecutive Nano step");
        tokens[i] = rows[i].token;
        ++i;
      } while (i < n && rows[i].slot == first.slot);
      validate(first.slot, first.pos, tokens.data() + start, i - start, !prompt);
      plan.runs[plan.nruns++] = {i - start, first.pos, first.slot, start};
    }
    begin_capture();
    stats = {};
    missed.reset();
    Batch result;
    using Clock = std::chrono::steady_clock;
    const bool time_rows = bench && !prompt && pair;
    const auto start = time_rows ? Clock::now() : Clock::time_point{};
    if (earlier.empty() && !kv_host_.staged() && !prompt && (window || n == plan.nruns)) {
      StepPlan batch{};
      batch.nrows = n;
      batch.window = window;
      for (uint32_t r = 0; r < n; ++r)
        batch.rows[r] = {rows[r].slot, rows[r].pos, uint32_t(rows[r].token), STEP_ROW_LOGITS};
      forward(rows[0].slot, rows[0].pos, tokens.data(), n, input, result, &batch);
      if (time_rows) {
        using Ms = std::chrono::duration<double, std::milli>;
        std::fprintf(stderr, "NANO_STEP rows=%u wall_ms=%.6f\n", n, Ms(Clock::now() - start).count());
      }
    } else {
      for (uint32_t i = 0; i < plan.nruns; ++i) {
        const auto &r = plan.runs[i];
        if (prompt) {
          const auto mode = i + 1 == plan.nruns ? input : StepInput::prompt_prefix;
          forward(r.slot, r.pos0, tokens.data() + r.row0, r.n, mode, result);
        } else {
          for (uint32_t j = 0; j < r.n; ++j) {
            forward(r.slot, r.pos0 + j, tokens.data() + r.row0 + j, 1, input, result);
            if (window) foreach_stage([&](Nano &s) { s.mixers_->save_verification_row(r.slot, r.row0 + j); });
          }
        }
      }
    }
    if (window && (!history.empty() || dflash_)) verifying = plan.nruns;
    for (uint32_t i = 0; i < plan.nruns; ++i) {
      const auto &r = plan.runs[i];
      auto &s = slots[r.slot];
      if (window) {
        s.pending = r.n;
        s.row0 = r.row0;
        s.verification = !prompt;
      } else {
        publish(r);
        s.position += r.n;
      }
    }
    return result;
  }
  void reset_slot(uint32_t s) override {
    auto lock = audit_lock();
    require_awake();
    if (slots.at(s).pending) throw std::invalid_argument("uncommitted Nano window");
    snapshot(s);
    foreach_stage([&](Nano &stage) { stage.mixers_->reset(s); });
    if (vision_) vision_->set(s, {});
    if (!history.empty()) {
      history[s] = {};
      for (uint32_t i = 0; i < feedback.nrows; ++i)
        if (feedback.rows[i].slot == s) feedback.rows[i].slot = UINT32_MAX;
    }
    slots.at(s) = {};
    slots[s].admitted = true;
    check(s, "reset");
  }
  // Prompt windows advance GDP in place. Verification writes KV in place too,
  // but publishes only the selected GDP prefix and its causal length.
  void commit(uint32_t s, uint32_t pos, uint32_t n) override {
    const CommitRun run{n, pos, s, 0};
    commit_runs(&run, 1);
  }
  void commit_runs(const CommitRun *runs, uint32_t n) override {
    auto lock = audit_lock();
    require_awake();
    if (!runs || !n || n > kRows || (verifying && n != verifying))
      throw std::invalid_argument("invalid Nano commit");
    CommitPlan plan{};
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      const auto &s = slots.at(r.slot);
      if (!r.n || r.n > s.pending || (!s.verification && r.n != s.pending) ||
          s.position != r.pos0 || s.row0 != r.row0)
        throw std::invalid_argument("invalid Nano commit run");
      for (uint32_t j = 0; j < i; ++j)
        if (runs[j].slot == r.slot) throw std::invalid_argument("duplicate Nano commit slot");
      plan.runs[plan.nruns++] = r;
    }
    if (slots[runs[0].slot].verification)
      foreach_stage([&](Nano &s) { s.mixers_->commit_runs(plan); });
    verifying = 0;
    publish_runs(runs, n);
    for (uint32_t i = 0; i < n; ++i) {
      auto &s = slots[runs[i].slot];
      s.position += runs[i].n;
      s.pending = 0;
      s.verification = false;
    }
  }
  void set_pages(uint32_t s, uint32_t first, const uint32_t *p, uint32_t n) override {
    auto lock = audit_lock();
    require_awake();
    if (slots.at(s).pending) throw std::invalid_argument("uncommitted Nano window");
    if (!history.empty()) {
      if (verifying) throw std::invalid_argument("uncommitted Nano capture");
      auto &pages = history[s].pages;
      if (first > pages.size() || n > pages_per_slot() - first || (n && !p))
        throw std::invalid_argument("invalid Nano mapped capacity");
      auto next = pages;
      next.resize(std::max(next.size(), size_t(first + n)));
      if (n) std::copy_n(p, n, next.begin() + first);
      auto sorted = next;
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("duplicate Nano page");
      foreach_stage([&](Nano &stage) { stage.mixers_->set_pages(s, first, p, n); });
      pages.swap(next);
    } else {
      foreach_stage([&](Nano &stage) { stage.mixers_->set_pages(s, first, p, n); });
    }
    // A plan can reset the new occupant before applying the old one's unmap.
    if (!first && n) slots[s].admitted = true;
  }
  bool private_prefix_tail() const override { return !history.empty(); }
  void unmap_pages(uint32_t s, uint32_t first) override {
    auto lock = audit_lock();
    require_awake();
    if (slots.at(s).pending || verifying) throw std::invalid_argument("uncommitted Nano window");
    foreach_stage([&](Nano &stage) { stage.mixers_->unmap_pages(s, first); });
    if (!first) slots[s].admitted = false;
    if (!history.empty() && history[s].pages.size() > first) history[s].pages.resize(first);
  }
  uint32_t page_classes() const override { return classes_; }
  uint64_t checkpoint_layout() const override { return layout_; }
  uint32_t kv_pages() const override { return kv_pages_cached_; }
  uint32_t pages_per_slot() const override { return pages_per_slot_cached_; }
  void copy_cells(uint32_t from, uint32_t to, uint32_t cells) override {
    auto lock = audit_lock();
    require_awake();
    foreach_stage([&](Nano &stage) { stage.mixers_->copy_page(to, from, cells); });
  }
  void kv_need(uint32_t used, uint32_t) override {
    auto lock = audit_lock();
    require_awake();
    if (used > kv_pages()) unsupported();
    foreach_stage([&](Nano &stage) {
      if (!stage.vm_share_) return;
      stage.kv_want_ = used;
      stage.ensure_kv(used);
    });
  }
  // The caller holds the audit lock. Backing a margin or draining the cache for sleep
  // must not change the number of pages the engine still needs.
  void publish_evictions() {
    if (!eviction_target_) return;
    const auto target = std::exchange(eviction_target_, 0);
    auto plan = std::exchange(evictions_, {});
    moe_->finish_evictions();
    for (const auto &ev : plan)
      for (const auto &mv : ev.moves) moe_->move_expert_slot(ev.layer, mv.from, mv.to);
    vm_share_->commit_evict_unmap(plan, target);
    flush_vm();
  }
  void ensure_kv(uint32_t used, bool ahead = false) {
    if (vm_share_->own_pages() >= used) return;
    publish_evictions();
    if (vm_share_->own_pages() >= used) return;
    if (vm_share_->blocks_needed_for_kv(used) > vm_share_->spare_blocks()) {
      moe_->finish_swaps(0);  // Eviction may unmap the slots the worker reads.
      const auto tables = weights.swap_tables();
      evictions_ = vm_share_->plan_evict_for_kv(used, use_, tables.spans);
      moe_->prepare_evictions(evictions_);
      eviction_target_ = used;
      if (!ahead) publish_evictions();
      return;
    } else {
      vm_share_->grow_kv(used);
    }
    flush_vm();
  }
  void kv_ahead() override {
    for (auto &stage : earlier) stage->kv_ahead();
    if (!vm_share_ || eviction_target_) return;
    const uint32_t target = std::min(kv_pages(), kv_want_ + kv_margin_);
    if (vm_share_->own_pages() < target && vm_share_->blocks_needed_for_kv(target) <= vm_share_->spare_blocks()) {
      vm_share_->grow_kv(target);
      flush_vm();
    }
  }
  void kv_back(uint32_t pages) override {
    auto lock = audit_lock();
    foreach_stage([&](Nano &stage) {
      if (stage.vm_share_ && pages > stage.kv_want_) {
        stage.kv_want_ = pages;
        stage.ensure_kv(pages);
      }
    });
  }
  void kvs_drop(uint32_t slot, uint32_t pages) override {
    auto lock = audit_lock();
    if (slot < slots.size() && !asleep_)
      foreach_stage([&](Nano &stage) { stage.mixers_->kvs_drop(slot, pages); });
  }
  uint32_t prompt_chunk() const override { return serial_ ? 0 : capacity; }
  uint32_t fetch_rows() const override { return capacity; }
  uint32_t decode_weight() const override { return 1; }
  const LoadInfo &info() const override { return earlier.empty() ? load : combined; }
  const StepStats &last_stats() const override { return stats; }
  uint32_t experts_cached() const override {
    if (!share_ || weights.experts.size() != banks_.experts()) return info().experts_per_layer;
    uint32_t gpu = 0;
    const auto count = [&](const Nano &stage) {
      for (const auto &e : stage.weights.experts)
        if (e.tier == Tier::gpu) ++gpu;
    };
    for (const auto &stage : earlier) count(*stage);
    count(*this);
    return gpu / Moe::layers;
  }
  uint32_t experts_floor() const override { return info().experts_per_layer; }
  NgramStats ngram_stats() const override { return {}; }
  std::vector<TraceRow> prompt_trace(uint32_t card) const override { return prompt_traces.at(card).rows(); }
  std::vector<TraceRow> step_trace(uint32_t card) const override { return step_traces.at(card).rows(); }
  std::vector<TraceRow> df_trace(uint32_t card) const override {
    if (dflash_)
      for (uint32_t c = 0; c < group.w; ++c)
        if (group.devs[c] == card) return dflash_->trace(c);
    return {};
  }
  const shared::BankLayout *expert_banks() const override { return &banks_; }
  uint32_t routing_width() const override { return Router::experts; }
  std::vector<uint32_t> routing_counts() const override {
    if (profile_.empty()) return {};
    const auto counts = bank_routing_counts();
    std::vector<uint32_t> legacy(pattern.size() * routing_width());
    for (size_t i = 0; i < banks_.target().size(); ++i) {
      const auto at = size_t(banks_.target()[i].layer) * routing_width();
      std::ranges::copy(banks_.range(i).row(std::span(counts)), legacy.begin() + at);
    }
    return legacy;
  }
  std::vector<uint32_t> bank_routing_counts() const override {
    auto counts = profile_;
    for (const auto &stage : earlier)
      for (size_t j = 0; j < counts.size(); ++j) counts[j] += stage->profile_[j];
    return counts;
  }
  void note_prompt_routing(bool add) override {
    if (!adapt_swaps_) return;
    for (auto &stage : earlier) stage->note_prompt_routing(add);
    if (add)
      for (size_t i = 0; i < use_.size(); ++i) use_[i] += kPromptRouting * prompt_use_[i];
    std::fill(prompt_use_.begin(), prompt_use_.end(), 0.0f);
  }
  uint64_t kv_page_bytes() const override {
    require_awake();
    uint64_t bytes = mixers_->kv_page_bytes();
    for (const auto &stage : earlier) bytes += stage->mixers_->kv_page_bytes();
    return bytes;
  }
  void read_pages(const uint32_t *pages, uint32_t n, uint8_t *dst) override {
    auto lock = audit_lock();
    require_awake();
    if (earlier.empty()) return mixers_->read_pages(pages, n, dst);
    shared::validate_page_ids(pages, n, kv_pages());
    if (n && !dst) throw std::invalid_argument("missing Nano KV read destination");
    for (uint32_t i = 0; i < n; ++i)
      foreach_stage([&](Nano &stage) {
        stage.mixers_->read_pages(pages + i, 1, dst);
        dst += stage.mixers_->kv_page_bytes();
      });
  }
  void write_pages(const uint32_t *pages, uint32_t n, const uint8_t *src) override {
    auto lock = audit_lock();
    require_awake();
    if (earlier.empty()) return mixers_->write_pages(pages, n, src);
    shared::validate_page_ids(pages, n, kv_pages());
    if (n && !src) throw std::invalid_argument("missing Nano KV write source");
    for (uint32_t i = 0; i < n; ++i)
      foreach_stage([&](Nano &stage) {
        stage.mixers_->write_pages(pages + i, 1, src);
        src += stage.mixers_->kv_page_bytes();
      });
  }
  bool kv_short() const {
    return vm_share_ && vm_share_->own_pages() < std::min(kv_pages(), kv_want_ + kv_margin_);
  }
  std::optional<uint32_t> swap_round(uint32_t max_swaps, SwapMode mode) override {
    auto lock = audit_lock();
    require_awake();
    if (!adapt_swaps_ || !max_swaps) return 0;
    shared::SwapGate gate;
    foreach_stage([&](const Nano &stage) { stage.moe_->check_swaps(gate, stage.kv_short()); });
    if (gate.defer(mode)) return std::nullopt;
    uint32_t remaining = max_swaps, groups = uint32_t(earlier.size() + 1), applied = 0;
    foreach_stage([&](Nano &stage) {
      const uint32_t budget = remaining / groups--;
      remaining -= budget;
      applied += stage.swap_stage(budget, mode != SwapMode::idle);
    });
    return applied;
  }
  uint32_t swap_stage(uint32_t limit, bool decay) {
    publish_evictions();
    const uint32_t applied = moe_->finish_swaps(limit);
    if (share_ && vm_share_) {
      const uint32_t own = vm_share_->own_pages();
      const uint32_t m = kv_margin_;
      if (kv_short()) {
        ensure_kv(std::min(kv_pages(), kv_want_ + 2 * m), true);
        return applied;
      }
      if (own > kv_want_ + 4 * m) {
        vm_share_->shrink_kv(kv_want_ + 2 * m);
        flush_vm();
      }
      if (refill_from_spare(limit - applied)) {
        if (decay) shared::decay_routing(use_);
        return applied;
      }
    }
    moe_->prepare_swaps(limit);
    if (decay) shared::decay_routing(use_);
    return applied;
  }
  bool swaps_ready() const override {
    for (const auto &stage : earlier)
      if (!stage->swaps_ready()) return false;
    return !moe_ || moe_->swaps_ready();
  }
  bool swaps_settled() const override {
    for (const auto &stage : earlier)
      if (!stage->swaps_settled()) return false;
    return !eviction_target_ && (!moe_ || moe_->swaps_settled());
  }
  void set_images(uint32_t slot, const Image *images, uint32_t n) override {
    if (vision_) vision_->set(slot, {images, n});
    else if (n) unsupported();
  }
  uint32_t image_tokens_max() const override { return vision_ ? Vision::limit : 0; }
  ImageShape image_shape() const override { return vision_ ? Vision::shape : ImageShape{}; }
  bool step_fits(const StepIn *, uint32_t n) const override { return n > 0 && n <= kRows; }
  Drafter *drafter() override { return drafter_.get(); }
  // shared::MtpPasses: forward to NativeDraft.
  void mtp_start(uint32_t slot, uint32_t first) override { draft_start(slot, first); }
  shared::MtpScores mtp_target_rows(RowSource, const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                    const uint32_t *from) override {
    return mtp_catchup(rows, n, keep, from);
  }
  uint32_t mtp_end(uint32_t slot) override { return draft_end(slot); }
  // NativeDraft (model.h): also exposed via shared::MtpDrafter above.
  bool drafting() const override { return serve_draft && !dflash_; }
  uint32_t draft_end(uint32_t slot) override {
    auto lock = audit_lock();
    return std::min(context, uint32_t(history.at(slot).pages.size()) * KV_PAGE_CELLS);
  }
  Batch mtp_catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep, const uint32_t *from) override {
    auto lock = audit_lock();
    return catchup(rows, n, keep, from, 0);
  }
  Candidates mtp_draft(uint32_t slot, uint32_t pos, int32_t token, uint32_t src) override {
    const StepIn row{slot, pos, token};
    return mtp_drafts(&row, 1, &src).front();
  }
  Batch mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *src) override {
    auto lock = audit_lock();
    if (!rows || !n || !src || n > feedback.nrows || feedback.step >= 3)
      throw std::invalid_argument("invalid Nano draft depth or rows");
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = rows[i];
      if (src[i] >= feedback.nrows || feedback.rows[src[i]].slot != r.slot ||
          feedback.rows[src[i]].pos + 1 != r.pos || uint32_t(r.token) >= V)
        throw std::invalid_argument("invalid Nano feedback");
      for (uint32_t j = 0; j < i; ++j)
        if (rows[j].slot == r.slot) throw std::invalid_argument("duplicate Nano feedback");
    }
    return predict(rows, n, src);
  }
  Batch mtp_catchup_prompt(const StepIn *rows, uint32_t n, uint32_t end, const std::vector<uint32_t> &keep) override {
    auto lock = audit_lock();
    if (end < n || end > captured.size()) throw std::invalid_argument("invalid Nano prompt tail");
    return catchup(rows, n, keep, nullptr, end - n);
  }
  void draft_start(uint32_t slot, uint32_t first) override {
    auto lock = audit_lock();
    // Nano always reads from zero, even when the caller supplies only a tail.
    // A short prompt window can start immediately after restore, before publish fills the deferred pair.
    if (history.empty() || (first > history.at(slot).valid && first != slots.at(slot).position))
      throw std::invalid_argument("invalid Nano draft start");
  }
  uint64_t slot_state_bytes() override {
    auto bytes = mixers_->checkpoint_bytes() + (history.empty() ? 0 : hidden_bytes) + sizeof(uint32_t);
    for (const auto &stage : earlier) bytes += stage->mixers_->checkpoint_bytes();
    return bytes;
  }
  void save_slot(uint32_t s, uint8_t *dst) override {
    require_awake();
    if (!dst || slots.at(s).pending) throw std::invalid_argument("invalid Nano checkpoint");
    auto *saved = dst;
    if (checkpoints.bounce && checkpoints.pool.contains(dst)) dst = checkpoints.bounce;
    const auto position = slots[s].position;
    size_t offset = 0;
    foreach_stage([&](Nano &stage) {
      stage.mixers_->save(s, dst + offset);
      offset += stage.mixers_->checkpoint_bytes();
    });
    if (!history.empty()) {
      auto *tail = dst + offset;
      if (position) {
        list.copy(tail, lanes[0].deferred + size_t(s) * E, hidden_bytes);
        list.synchronize();
      } else {
        std::memset(tail, 0, hidden_bytes);
      }
    }
    std::memcpy(dst + slot_state_bytes() - sizeof(position), &position, sizeof(position));
    if (saved != dst) std::memcpy(saved, dst, slot_state_bytes());
  }
  void load_slot(uint32_t s, const uint8_t *src) override {
    auto lock = audit_lock();
    require_awake();
    if (!src || slots.at(s).pending) throw std::invalid_argument("invalid Nano restore");
    if (checkpoints.bounce && checkpoints.pool.contains(src)) {
      std::memcpy(checkpoints.bounce, src, slot_state_bytes());
      src = checkpoints.bounce;
    }
    uint32_t position;
    std::memcpy(&position, src + slot_state_bytes() - sizeof(position), sizeof(position));
    if (position > context) throw std::invalid_argument("invalid Nano checkpoint position");
    size_t offset = 0;
    foreach_stage([&](Nano &stage) {
      stage.mixers_->load(s, src + offset);
      offset += stage.mixers_->checkpoint_bytes();
    });
    if (!history.empty()) {
      record([&](ze::List &q, Lane &d, const Connections &) {
        q.copy(d.deferred + size_t(s) * E, src + offset, hidden_bytes);
      });
      flush();
      history[s].valid = position ? position - 1 : 0;
      history[s].valid_token = kNoToken;
      history[s].captured = false;
      for (uint32_t i = 0; i < feedback.nrows; ++i)
        if (feedback.rows[i].slot == s) feedback.rows[i].slot = UINT32_MAX;
    }
    slots[s].position = position;
  }
  void *alloc_pinned(size_t bytes) override { return rt.alloc_host(bytes); }
  void free_pinned(void *p) override { rt.free(p); }
  void alloc_checkpoints(uint32_t count, uint64_t bytes, std::vector<uint8_t *> &out) override {
    if (count && bytes != slot_state_bytes()) throw std::invalid_argument("wrong Nano checkpoint size");
    checkpoints.allocate(rt, load, count, bytes, out);
    update_info();
  }
  void free_checkpoints(std::vector<uint8_t *> &ptrs) override { checkpoints.release(rt, load, ptrs); update_info(); }
  void sleep() override {
    auto lock = audit_lock();
    if (asleep_) return;
    if (verifying) throw std::invalid_argument("uncommitted Nano window");
    for (const auto &s : slots)
      if (s.pending) throw std::invalid_argument("uncommitted Nano window");
    for (auto &stage : earlier) stage->sleep();
    publish_evictions();
    moe_->finish_swaps(0);
    if (vm_share_) ensure_kv(kv_pages());
    release_device();
  }
  void wake() override {
    auto lock = audit_lock();
    if (!asleep_) return;
    // Refills borrow host slots. A failed wake must retry from the floor placement.
    std::vector<ResidentExpert> saved;
    if (share_) saved = weights.experts;
    try {
      for (auto &stage : earlier) stage->wake();
      rt.begin_binding();
      weights.reload_device(rt);
      allocate_device(false);
      rt.end_binding();
      for (uint32_t c = 0; c < load.cards; ++c)
        load.expert_budget[c] = expert_budget(card_vram_[c], load.device_bytes[c], floor_slots_ * weights.parts.bytes(c), reserve_bytes_);
      asleep_ = false;
      update_info();
    } catch (...) {
      for (auto &stage : earlier) stage->sleep();
      release_device();
      if (share_) weights.experts.swap(saved);
      throw;
    }
  }
};
}  // namespace

bool matches_model(const SafetensorsSource &src) {
  return matches(src);
}

template <typename Load>
static std::unique_ptr<Nano> build(const Json &params, const Options &opt, bool draft, Load load,
                                   Nano::Transition *tx = nullptr) {
  const auto start = std::chrono::steady_clock::now();
  const auto w = load();
  if (!tx && !opt.routing_profile) throw std::runtime_error("Nano requires a placement plan");
  const uint64_t pool = opt.kv_pages ? uint64_t(opt.kv_pages) * KV_PAGE_CELLS : uint64_t(opt.slots) * opt.max_ctx;
  if (!opt.slots || !opt.max_ctx || opt.max_ctx > std::min(max_context, w.shape.max_position_embeddings) ||
      opt.max_ctx % KV_PAGE_CELLS ||
      pool < opt.max_ctx || pool > UINT32_MAX || opt.prompt_chunk > Moe::max_capacity ||
      !opt.candidates || opt.candidates > 64)
    unsupported();
  std::ifstream file;
  if (!tx) file.open(*opt.routing_profile);
  file.exceptions(std::ios::badbit);
  const auto &pattern = w.shape.pattern;
  if (!draft && !opt.draft_dir.empty() &&
      (w.shape.vocab_size != ModelShape{}.vocab_size || pattern != target_params().at("hybrid_layer_pattern").string))
    throw std::invalid_argument("Nano DFlash requires its trained layer schedule and vocabulary");
  const auto banks = bank_layout(pattern, draft);
  Moe::check_banks(banks, opt.prompt_chunk);
  auto plan = tx ? tx->placement() : read_placement(file, banks, opt.experts_per_layer);
  if (!opt.host_experts.empty()) {
    if (opt.host_experts.size() != plan.size()) throw std::invalid_argument("wrong Nano host expert cap count");
    for (size_t i = 0; i < plan.size(); ++i) {
      auto &p = plan[i];
      if (opt.host_experts[i] > banks.target()[i].experts) throw std::invalid_argument("invalid Nano host expert cap");
      const uint32_t keep = std::min(opt.host_experts[i], p.host);
      p.disk += p.host - keep;
      p.host = keep;
    }
  }
  auto world = std::make_shared<ze::Runtime>(1, [&](uint32_t visible) {
    if (!opt.ranks.empty() && opt.ranks.size() > visible) throw std::invalid_argument("missing GPU");
    return active_cards(opt.max_cards, visible, draft);
  }, opt.devices());
  const uint64_t head = uint64_t(w.shape.vocab_size) * E * 2 + (opt.draft_dir.empty() ? 0 : 2ull << 30);
  auto groups = shared::discover_groups(*world, nullptr, uint32_t(plan.size()), head, opt);
  shared::bind_ranges(groups, opt.ranks, Experts::hidden, 128);
  const auto split = tx ? (shared::page_classes_of(groups) == 2 ? split_resident(w) : std::vector<SplitTensor>{})
                        : read_split(file, shared::page_classes_of(groups), opt.kv_pages);
  if (tx && tx->move.target.classes != shared::page_classes_of(groups))
    throw std::invalid_argument("inconsistent Nano page classes");
  const uint64_t reserved = opt.anon_arena && opt.hugetlb_arena ? uint64_t(opt.arena_huge_pieces) << 30 : 0;
  if (tx) {
    std::vector<uint8_t> huge;
    for (const auto &p : tx->old.front().weights.arena().pieces())
      huge.push_back(tx->old.front().weights.host_pool().contains(p.at));
    uint64_t slots = 0;
    for (const auto &p : plan) slots += p.host;
    constexpr uint64_t piece = 1ull << 30;
    const auto want = cpu::Arena::piece_budget(piece, Experts::slot_bytes, slots) / piece;
    tx->reuse = shared::recycle(huge, want, reserved / piece);
  }
  auto arena = std::make_shared<ExpertArena>(tx ? uint64_t(tx->reuse.extra_huge) << 30 : reserved);
  std::vector<std::unique_ptr<Nano>> stages;
  std::unique_ptr<Nano> model;
  try {
    for (const auto &g : groups) {
      const auto [lo, hi] = banks.blocks(g.l0, g.l1);
      for (uint32_t i = 0; i < plan.size(); ++i) plan[i].owned = i >= g.l0 && i < g.l1;
      const auto owns = [&](const std::string &name) {
        if (name.starts_with("layers.")) {
          const auto layer = std::stoul(name.substr(7));
          return lo <= layer && layer < hi;
        }
        if (name == "tok_embeddings.weight")
          return !lo || (hi == pattern.size() && (draft || !opt.draft_dir.empty()));
        return hi == pattern.size();
      };
      Weights local{w.paths, {}, w.gguf, w.shape};
      for (const auto &[name, tensor] : w.tensors)
        if (owns(name)) local.tensors.emplace(name, tensor);
      std::vector<SplitTensor> parts;
      if (g.w == 2)
        for (const auto &d : split)
          if (owns(d.name)) parts.push_back(d);
      stages.push_back(std::make_unique<Nano>(params, opt, local, plan, parts, draft, world, groups, g, lo, hi, arena,
                                              banks, tx));
      stages.back()->bind(opt, plan, draft, tx);
    }
    model = std::move(stages.back());
    stages.pop_back();
    model->connect(std::move(stages), opt, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), tx);
    if (tx) {
      tx->migrate(*model);
      tx->copies.clear();
    }
    return model;
  } catch (...) {
    if (tx) {
      tx->move.drain.reverse();
      tx->copies.clear();
    }
    throw;
  }
}

void Nano::Transition::prepare() {
  const auto &t = move.target;
  if (!t.gpu || t.banks != source.banks_.target().size())
    throw std::invalid_argument("missing Nano target banks");
  if (source.verifying || std::any_of(source.slots.begin(), source.slots.end(), [](const auto &s) { return s.pending; }))
    throw std::invalid_argument("uncommitted Nano window");
  for (auto p : std::span(t.page_map, t.old_pages))
    if (p != ENGINE_NO_PAGE) pages = std::max(pages, p + 1);
  auto &d = move.drain;
  d.host(Experts::slot_bytes);
  source.foreach_stage([&](Nano &s) {
    s.publish_evictions();
    if (s.vm_share_) move.require_backing(s.vm_share_->own_pages());
    s.moe_->finish_swaps(0);
    if (s.pair && s.lib.peer_access()) {
      auto buffers = std::make_shared<PeerBuffers>();
      d.scratch(s.rt, [&s, buffers] {
        s.decode_cache = {};
        s.draft_cache = {};
        s.pair->begin();
        s.mixers_->peer_buffers(*buffers);
        s.moe_->peer_buffers(*buffers);
        if (s.dflash_) s.dflash_->peer_buffers(*buffers);
        for (uint32_t c = 0; c < 2; ++c) {
          auto &lane = s.lanes[c];
          buffers->add(c, lane.block, &lane.device_ptrs);
          buffers->add(c, lane.remote, &lane.device_ptrs);
          lane.embedding = nullptr;
        }
        buffers->release(s.rt);
      }, [&s, buffers] {
        buffers->restore(s.rt);
        for (auto &lane : s.lanes) lane.embedding = lane.block;
      });
    }
    auto &v = old.emplace_back(s.weights);
    for (uint32_t i = s.group.l0; i < s.group.l1; ++i)
      for (const auto &e : s.weights.row(i))
        if (e.tier == Tier::host) d.remember(i, e.data, Experts::slot_bytes);
    for (uint32_t c = 0; c < s.load.cards; ++c) {
      auto &up = d.reader(s.rt, c);
      v.up[c] = &up;
      auto &vm = s.vm_share_;
      if (vm)
        for (auto &block : vm->cards[c].spare) d.spare(s.rt, c, block, vm->blk);
      d.source(s.rt, c, up, s.card_vram_[c]);
      if (s.pair && s.lib.peer_access()) d.transfer.exchange(up, s.lanes[c].block);
      if (vm)
        for (auto &r : vm->cards[c].kv) d.range(s.rt, c, up, r, vm->blk);
      auto &cache = vm ? vm->cards[c].cache : s.weights.vm_cache_regions(c);
      for (uint32_t i = s.group.l0; i < s.group.l1; ++i)
        d.range(s.rt, c, up, cache.at(i), s.weights.vm_block(), i);
    }
  });
}

Weights Nano::Transition::descriptors() {
  // All groups share the same file ids. Reunite only their named descriptors.
  auto w = old.front().weights.metadata();
  for (const auto &v : std::span(old).subspan(1)) {
    const auto &other = v.weights.metadata();
    w.tensors.insert(other.tensors.begin(), other.tensors.end());
  }
  return w;
}

std::vector<LayerPlan> Nano::Transition::placement() {
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < move.target.banks; ++i) {
    const auto &b = source.banks_.target()[i];
    const uint32_t gpu = move.target.gpu[i];
    if (gpu > b.experts) throw std::invalid_argument("invalid Nano expert count");
    const auto it = std::find_if(old.begin(), old.end(), [&](const auto &v) { return v.weights.owns(i); });
    if (it == old.end()) throw std::logic_error("missing Nano source bank");
    const auto order = it->weights.order(i);
    if (!source.adapt_swaps_) {
      plan.push_back({b.layer, gpu, b.experts - gpu, 0, std::vector<uint32_t>(order.begin(), order.end())});
      continue;
    }
    // Prefer current cache entries, then the existing spill order, before bringing disk entries in.
    std::vector<uint32_t> scores(b.experts);
    for (const auto &e : it->weights.row(i))
      scores[e.id] = (2 - uint32_t(e.tier)) * b.experts;
    for (uint32_t j = 0; j < order.size(); ++j) scores[order[j]] += b.experts - j;
    plan.push_back({b.layer, gpu, b.experts - gpu, 0, expert_priority<uint32_t>(b.experts, scores)});
  }
  return plan;
}

void Nano::Transition::migrate(Nano &model) {
  const auto &t = move.target;
  const auto bytes = source.slot_state_bytes();
  if (model.kv_pages() != t.pages || model.slot_state_bytes() != bytes || model.V != source.V ||
      model.history.size() != source.history.size())
    throw std::invalid_argument("incompatible Nano state");
  model.slots = source.slots;
  model.captured = source.captured;
  model.feedback = source.feedback;
  model.bank = source.bank;
  model.history = source.history;
  for (auto &h : model.history) h.pages.clear();
  for (uint32_t s = 0; s < move.tables.size(); ++s) {
    const auto &p = move.tables[s];
    if (move.positions[s] == UINT32_MAX) {
      model.slots[s] = {};
      if (!model.history.empty()) model.history[s] = {};
    }
    if (!p.empty()) model.set_pages(s, 0, p.data(), p.size());
  }
  auto &copy = move.drain.transfer;
  model.foreach_stage([&](Nano &dst) {
    source.foreach_stage([&](Nano &src) {
      dst.mixers_->migrate(copy, *src.mixers_, {t.page_map, t.old_pages}, move.positions);
      for (auto i = std::max(src.group.l0, dst.group.l0); i < std::min(src.group.l1, dst.group.l1); ++i) {
        auto keep = [&](auto &a, auto &b) {
          if (a.empty()) return;
          const auto r = src.banks_.range(i);
          const auto before = r.row(std::span(a));
          std::copy(before.begin(), before.end(), r.row(std::span(b)).begin());
        };
        keep(src.use_, dst.use_);
        keep(src.prompt_use_, dst.prompt_use_);
        keep(src.profile_, dst.profile_);
      }
    });
  });
  if (model.drafter_) model.drafter_->inherit(*source.drafter_);
  if (!model.history.empty()) {
    // The committed MTP features are replicated. The quantized head has two
    // separate vocabulary bands (codes, scales); neither is rebuilt from BF16.
    const auto &a = old.back().up;
    const auto &b = copies.back()->target.up;
    for (uint32_t r = 0; r < model.load.cards; ++r) {
      auto &out = model.lanes[r];
      const auto &in = source.lanes[0];
      copy.copy({b[r], out.deferred}, {a[0], in.deferred}, model.slots.size() * hidden_bytes);
      for (uint32_t j = 0; j < 2; ++j)
        copy.copy({b[r], out.draft_hidden[j]}, {a[0], in.draft_hidden[j]}, kRows * hidden_bytes);
      if (!out.draft_head) continue;
      size_t offset = 0;
      for (size_t n : {16, 1}) {
        const size_t total = size_t(model.V) * (E / 32) * n;
        const size_t width = total / model.load.cards;
        std::vector<shared::Stripe> parts;
        for (uint32_t c = 0; c < source.load.cards; ++c)
          parts.push_back({{a[c], source.lanes[c].draft_head + offset / source.load.cards}, total / source.load.cards});
        copy.stripes({b[r], out.draft_head + offset / model.load.cards}, parts, r * width, width, 1);
        offset += total;
      }
    }
  }
  // GDP checkpoints use global layer order, not the resident rank layout.
  if (!move.checkpoints.empty()) {
    model.alloc_checkpoints(move.checkpoints.size(), bytes, move.converted);
    for (size_t i = 0; i < move.checkpoints.size(); ++i)
      if (move.checkpoints[i]) std::memcpy(move.converted[i], move.checkpoints[i], bytes);
  }
}

std::unique_ptr<Model> Nano::replace(Migration &move) {
  auto lock = audit_lock();
  require_awake();
  Transition tx{*this, move};
  tx.prepare();
  return build(params_, move.options(options_), !history.empty(), [&] { return tx.descriptors(); }, &tx);
}

static std::unique_ptr<Nano> build(const SafetensorsSource &src, const Options &opt, bool draft) {
  return build(src.params, opt, draft, [&] { return load_weights(src, draft); });
}

std::unique_ptr<Model> open_gguf(const std::string &path, const Options &opt) {
  const bool mtp = !opt.draft_dir.empty() && !std::filesystem::is_directory(opt.draft_dir);
  if (!mtp && !opt.draft_dir.empty() && !shared::is_dflash_dir(opt.draft_dir))
    throw std::invalid_argument("Nano requires a GGUF MTP file or a DFlash 2 directory");
  return build(target_params(), opt, mtp, [&] { return load_gguf(path, mtp ? opt.draft_dir : ""); });
}

std::unique_ptr<Model> open(const SafetensorsSource &src, const Options &opt) {
  const bool draft = !opt.draft_dir.empty() && std::filesystem::equivalent(src.directory, opt.draft_dir);
  if (!draft && !opt.draft_dir.empty() && !shared::is_dflash_dir(opt.draft_dir))
    throw std::invalid_argument("Nano requires its target MTP or a DFlash 2 directory");
  return build(src, opt, draft);
}

std::unique_ptr<Model> open_verifier(const SafetensorsSource &src, const Options &opt) {
  return build(src, opt, true);
}

NativeDraft &native_draft(Model &model) { return dynamic_cast<Nano &>(model); }

DecodeReadback decode_readback(Model &model) { return dynamic_cast<Nano &>(model).decode_readback(); }

std::vector<uint8_t> target_cells(Model &model, uint32_t slot) {
  return dynamic_cast<Nano &>(model).target_cells(slot);
}

std::vector<uint8_t> draft_cells(Model &model, uint32_t slot) {
  return dynamic_cast<Nano &>(model).draft_cells(slot);
}

Batch replay_draft(const SafetensorsSource &src, const Options &opt, const uint16_t *residual,
                   const int32_t *tokens, uint32_t rows) {
  constexpr uint32_t depths = 3;
  if (rows < 2 || rows > opt.max_ctx || opt.max_ctx - rows < depths - 1)
    throw std::invalid_argument("draft replay needs history and room for three predictions");
  const auto &depth = src.params.at("mtp").at("depth");
  if (rows - 1 > opt.prompt_chunk || depth.kind != Json::Kind::Number || depth.number != depths) unsupported();
  auto model = build(src, opt, true);
  return model->replay(residual, tokens, rows, nullptr);
}

Batch replay_draft(Model &model, const uint16_t *residual, const int32_t *tokens, uint32_t rows,
                   std::vector<uint8_t> &cells) {
  return dynamic_cast<Nano &>(model).replay(residual, tokens, rows, &cells);
}
}  // namespace engine::nemochonk
