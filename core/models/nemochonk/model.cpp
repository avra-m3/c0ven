#include "models/nemochonk/model.h"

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
#include <mutex>
#include <optional>

#include "load/safetensors.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/ffn.h"
#include "models/nemochonk/mixers.h"
#include "models/nemochonk/moe.h"
#include "models/nemochonk/placement.h"

namespace engine::nemochonk {
namespace {
using Candidates = std::vector<Candidate>;
using Batch = std::vector<Candidates>;
constexpr uint32_t E = Router::E, V = 262144;

[[noreturn]] void unsupported() { throw std::runtime_error("unsupported Nano operation"); }

class Nano final : public Model {
  ze::Runtime rt;
  ze::Library lib{rt};
  ze::List list{rt, 0, ze::List::immediate};
  Residency weights;
  Connections hc;
  FFN dense{lib, weights, 0};
  Mixers mixers;
  Moe moe;
  std::string pattern;
  uint32_t context, capacity, k;
  struct Slot {
    uint32_t position = 0, pending = 0, row0 = 0;
    bool admitted = false;
  };
  std::vector<Slot> slots;
  // Admission and release hold the engine mutex; forwards run without it. Never
  // call back into the engine while holding this lock, even between snapshots.
  std::mutex audit_mutex;
  std::vector<Mixers::StateHash> audit_before;
  std::unique_lock<std::mutex> audit_lock() {
    if (audit_before.empty()) return {};
    return std::unique_lock<std::mutex>(audit_mutex);
  }

  void snapshot(uint32_t actor) {
    for (uint32_t i = 0; i < audit_before.size(); ++i) {
      const auto &s = slots[i];
      if (i != actor && s.admitted) audit_before[i] = mixers.state_hash(i, s.position + s.pending);
    }
  }

  void check(uint32_t actor, const char *op, uint32_t pos = 0, uint32_t rows = 0) {
    for (uint32_t i = 0; i < audit_before.size(); ++i) {
      const auto &s = slots[i];
      if (i == actor || !s.admitted) continue;
      const auto &a = audit_before[i];
      const auto b = mixers.state_hash(i, s.position + s.pending);
      const bool ok = a.gdp == b.gdp && a.pages == b.pages && a.page_bytes == b.page_bytes;
      std::fprintf(stderr,
                   "NANO_AUDIT_STATE op=%s slot=%u pos=%u rows=%u peer=%u tokens=%u gdp_bytes=%zu page_bytes=%zu "
                   "gdp_before=%016" PRIx64 " gdp_after=%016" PRIx64 " pages_before=%016" PRIx64
                   " pages_after=%016" PRIx64 " ok=%d\n",
                   op, actor, pos, rows, i, s.position + s.pending, mixers.checkpoint_bytes(), b.page_bytes,
                   a.gdp, b.gdp, a.pages, b.pages, int(ok));
      if (!ok) throw std::runtime_error("Nano peer state changed during " + std::string(op));
    }
  }
  LoadInfo load;
  StepStats stats;
  std::bitset<72> missed;
  uint16_t *residual, *shortcut, *collapsed, *norm, *block, *sum;
  uint32_t *ids, *counts, *one, *indices, *got;
  float *logits, *values;
  FFN::Scratch scratch;
  std::ofstream trace, full, predictions, times;
  std::vector<char> staging;
  bool bench = false;
  uint32_t trace_pos = UINT32_MAX;
  static constexpr size_t max_launches = 4096;
  uint64_t *trace_ticks = nullptr;

  template <class T>
  T *device(size_t n) {
    return static_cast<T *>(rt.alloc_device(0, n * sizeof(T)));
  }

  void dump(std::ofstream &out, const void *src, size_t bytes) {
    if (!out.is_open()) return;
    staging.resize(bytes);
    list.copy(staging.data(), src, bytes);
    list.synchronize();
    out.write(staging.data(), bytes);
  }

  Candidates head(const uint16_t *last, bool capture) {
    hc.read(list, 1, last, "wide_residual_readout", "norm", collapsed, norm);
    const void *none = nullptr;
    list.launch(lib.get(0, "common", "mv_xmx_bf16"),
                {weights.trunk.at("output.weight"), V, E, E, norm, one, logits, V, 0u, 1.f, V, 4u, none}, V / 16, 1, 1,
                64);
    list.launch(lib.get(0, "common", "topk_rows"), {logits, V, V, k, 0u, one, indices, values, got}, 1, 1, 1, 1024);
    list.synchronize();
    if (capture) dump(full, logits, V * sizeof(float));
    if (!*got || *got > k) throw std::runtime_error("invalid Nano candidate count");
    Candidates result;
    for (uint32_t i = 0; i < *got; ++i) result.push_back({int32_t(indices[i]), values[i]});
    std::sort(result.begin(), result.end(),
              [](Candidate a, Candidate b) { return a.logit == b.logit ? a.token < b.token : a.logit > b.logit; });
    if (capture && predictions.is_open())
      predictions.write(reinterpret_cast<const char *>(&result.front().token), sizeof(int32_t));
    return result;
  }

  void validate(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n) const {
    const auto &s = slots.at(slot);
    if (!tokens || !n || n > capacity || s.pending || pos != s.position || n > context - pos)
      throw std::invalid_argument("invalid Nano position or length");
    for (uint32_t i = 0; i < n; ++i)
      if (uint32_t(tokens[i]) >= V) throw std::invalid_argument("invalid Nano token");
  }

  void forward(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n, bool prompt, bool all, Batch &result) {
    if (audit_before.empty()) return compute(slot, pos, tokens, n, prompt, all, result);
    snapshot(slot);
    compute(slot, pos, tokens, n, prompt, all, result);
    check(slot, prompt ? "prompt" : "decode", pos, n);
  }

  void compute(uint32_t slot, uint32_t pos, const int32_t *tokens, uint32_t n, bool prompt, bool all, Batch &result) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    std::optional<ze::ListProfile> profile;
    const bool detail = bench && !prompt && slot == 0 && pos == trace_pos;
    if (bench) profile.emplace(detail ? trace_ticks : nullptr, max_launches);
    MoeTimes total;
    double moe_ms = 0, moe_wait_ms = 0;
    const auto start = bench ? Clock::now() : Clock::time_point{};
    std::vector<uint32_t> live((n + 7) / 8, 8);
    live.back() = (n - 1) % 8 + 1;
    list.copy(counts, live.data(), live.size() * 4);
    list.copy(ids, tokens, n * 4);
    hc.embed(list, n, ids, residual);
    const size_t bytes = size_t(n) * 3 * E * 2;
    for (uint32_t i = 0; i < pattern.size(); ++i) {
      if (detail) profile->group = int(i);
      const char tag = pattern[i];
      const uint32_t layer = i - (tag == 'E');
      const auto base = "layers." + std::to_string(layer) + (tag == '-' || tag == 'E' ? ".ffn" : ".attention");
      // The shortcut gate reads the residual before the preceding mixer overwrites it.
      if (pattern[i + 1] == 'E') list.copy(shortcut, residual, bytes);
      if (tag == 'E') {
        list.synchronize();
        const double waited = bench ? profile->wait_ms : 0;
        const auto before = bench ? Clock::now() : Clock::time_point{};
        auto t = moe.run(layer, n, shortcut, residual, sum, block, nullptr, prompt);
        if (bench) {
          moe_ms += Ms(Clock::now() - before).count();
          moe_wait_ms += profile->wait_ms - waited;
          total += t;
        }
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
      } else {
        hc.read(list, n, residual, base + "_connection.reader", base + "_norm", collapsed, norm);
        if (tag == '-') {
          dense.record(list, i, false, n, counts, norm, scratch, block);
        } else {
          list.synchronize();
          mixers.run(i, pos, n, prompt, norm, block, nullptr, slot);
        }
      }
      hc.write(list, n, residual, base + "_connection.writer", block);
      dump(trace, residual, bytes);
    }
    if (detail) profile->group = int(pattern.size());
    for (uint32_t r = all ? 0 : n - 1; r < n; ++r) result.push_back(head(residual + size_t(r) * 3 * E, r + 1 == n));
    stats.layers_missed = uint32_t(missed.count());
    if (!bench) return;
    const double wall_ms = Ms(Clock::now() - start).count();
    std::fprintf(stderr,
                 "NANO_BENCH pos=%u slot=%u rows=%u prompt=%d wall_ms=%.6f non_moe_ms=%.6f moe_ms=%.6f "
                 "host_wait_ms=%.6f moe_host_wait_ms=%.6f waits=%zu traced=%d launches=%zu dropped=%zu "
                 "gpu=%u host=%u disk=%u gpu_bytes=%" PRIu64 " host_bytes=%" PRIu64 " disk_bytes=%" PRIu64
                 " gpu_ms=%.6f cpu_ms=%.6f read_ms=%.6f wait_ms=%.6f overlap_ms=%.6f read_overlap_ms=%.6f "
                 "join_ms=%.6f moe_wall_ms=%.6f\n",
                 pos, slot, n, int(prompt), wall_ms, wall_ms - moe_ms, moe_ms, profile->wait_ms, moe_wait_ms,
                 profile->waits, int(detail), profile->launches.size(), profile->dropped, total.gpu, total.host,
                 total.disk, total.gpu_bytes, total.host_bytes, total.disk_bytes, total.gpu_ms, total.cpu_ms,
                 total.read_ms, total.wait_ms, total.overlap_ms, total.read_overlap_ms, total.join_ms, total.wall_ms);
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

 public:
  Nano(const SafetensorsSource &src, const Options &o, const Weights &w, const std::vector<LayerPlan> &plan)
      : weights(rt, w, plan),
        hc{lib,
           weights,
           0,
           E,
           3,
           src.params.at("norm_eps"),
           src.params.at("residual").at("wide_residual").at("retention").at("max_forget")},
        mixers(rt, lib, weights, o.max_ctx, o.prompt_chunk, o.slots, o.kv_pages),
        moe(rt, {hc, src.params.at("moe").at("routed_scale")}, weights, o.prompt_chunk, o.cpu_threads),
        pattern(src.params.at("hybrid_layer_pattern").get<std::string>()),
        context(o.max_ctx),
        capacity(o.prompt_chunk),
        k(o.candidates),
        slots(o.slots) {
    const size_t rows = (capacity + 7) / 8 * 8;
    residual = device<uint16_t>(rows * 3 * E);
    shortcut = device<uint16_t>(rows * 3 * E);
    collapsed = device<uint16_t>(rows * E);
    norm = device<uint16_t>(rows * E);
    block = device<uint16_t>(rows * E);
    sum = device<uint16_t>(rows * Router::latent);
    ids = device<uint32_t>(rows);
    counts = device<uint32_t>(rows / 8);
    one = device<uint32_t>(1);
    uint32_t single = 1;
    list.copy(one, &single, 4);
    list.synchronize();
    logits = device<float>(V);
    indices = static_cast<uint32_t *>(rt.alloc_host(k * 4));
    values = static_cast<float *>(rt.alloc_host(k * 4));
    got = static_cast<uint32_t *>(rt.alloc_host(4));
    scratch = {device<float>(8 * FFN::dense), device<float>(8 * E), device<uint16_t>(8 * FFN::dense)};
    load.cards = 1;
    load.vocab = V;
    load.device_bytes[0] = rt.device_bytes(0);
    load.arena_anon = true;
    for (const auto &p : plan) {
      load.experts_per_layer += p.gpu;
      load.arena_bytes += p.host * Experts::slot_bytes;
      load.expert_budget[0] += p.gpu * Experts::slot_bytes;
    }
    load.experts_per_layer /= plan.size();
    if (const auto *flag = std::getenv("NANO_AUDIT_STATE"); flag && std::strcmp(flag, "1") == 0)
      audit_before.resize(o.slots);
    if (const auto *flag = std::getenv("NANO_BENCH")) bench = std::strcmp(flag, "1") == 0;
    if (const auto *p = std::getenv("NANO_TRACE_POS"); bench && p) {
      const auto *end = p + std::strlen(p);
      const auto parsed = std::from_chars(p, end, trace_pos);
      if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid NANO_TRACE_POS");
      trace_ticks = static_cast<uint64_t *>(rt.alloc_host(2 * max_launches * sizeof(uint64_t)));
    }
    if (auto *dir = std::getenv("NANO_TRACE_DIR")) {
      for (auto *f : {&trace, &full, &predictions}) f->exceptions(std::ios::badbit | std::ios::failbit);
      trace.open(std::filesystem::path(dir) / "residuals.bin", std::ios::binary);
      full.open(std::filesystem::path(dir) / "logits.bin", std::ios::binary);
      predictions.open(std::filesystem::path(dir) / "greedy.bin", std::ios::binary);
    }
    if (auto *path = std::getenv("NANO_TIMES")) {
      times.exceptions(std::ios::badbit | std::ios::failbit);
      times.open(path);
      times << "pos\tlayer\trows\tgpu\thost\tdisk\tdisk_bytes\tgpu_ms\tcpu_ms\tread_ms\twait_ms\toverlap_ms\tjoin_ms"
               "\twall_ms\tread_overlap_ms\tstaged_host\tstaged_disk\tcopy_bytes\tcopy_ms\tread_copy_overlap_ms"
               "\tstage_wait_ms\tstaged_gpu_ms\n"
            << std::setprecision(12);
    }
  }
  void elapsed(double seconds) { load.seconds = seconds; }
  Batch prompt_runs(const PromptRun *runs, uint32_t n, const int32_t *, uint32_t) override {
    auto lock = audit_lock();
    if (!runs || !n || n > PROMPT_MAX_RUNS) throw std::invalid_argument("invalid Nano prompt batch");
    uint32_t left = capacity;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      if (r.n > left) throw std::invalid_argument("Nano prompt exceeds chunk");
      for (uint32_t j = 0; j < i; ++j)
        if (runs[j].slot == r.slot) throw std::invalid_argument("duplicate Nano prompt slot");
      validate(r.slot, r.pos0, r.tokens, r.n);
      left -= r.n;
    }
    stats = {};
    missed.reset();
    Batch result;
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      // Writers packed beside prompts also stage their misses on the GPU, even for one row.
      forward(r.slot, r.pos0, r.tokens, r.n, true, false, result);
      slots[r.slot].position += r.n;
    }
    return result;
  }
  Batch step(const StepIn *rows, uint32_t n, bool window, bool prompt) override {
    auto lock = audit_lock();
    if (!rows || !n || n > STEP_MAX_ROWS) throw std::invalid_argument("invalid Nano step");
    if (window && !prompt) unsupported();
    std::array<int32_t, STEP_MAX_ROWS> tokens;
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
      validate(first.slot, first.pos, tokens.data() + start, i - start);
      plan.runs[plan.nruns++] = {i - start, first.pos, first.slot, start};
    }
    stats = {};
    missed.reset();
    Batch result;
    for (uint32_t i = 0; i < plan.nruns; ++i) {
      const auto &r = plan.runs[i];
      if (prompt) {
        forward(r.slot, r.pos0, tokens.data() + r.row0, r.n, true, true, result);
      } else {
        for (uint32_t j = 0; j < r.n; ++j)
          forward(r.slot, r.pos0 + j, tokens.data() + r.row0 + j, 1, false, true, result);
      }
      auto &s = slots[r.slot];
      if (window) {
        s.pending = r.n;
        s.row0 = r.row0;
      } else {
        s.position += r.n;
      }
    }
    return result;
  }
  void reset_slot(uint32_t s) override {
    auto lock = audit_lock();
    snapshot(s);
    mixers.reset(s);
    slots.at(s) = {};
    slots[s].admitted = true;
    check(s, "reset");
  }
  void audit_release(uint32_t s, bool after) override {
    if (audit_before.empty()) return;
    // engine_release pairs these calls on one thread around the used flag.
    // Transfer ownership only after the first snapshot succeeds.
    if (!after) {
      auto lock = audit_lock();
      snapshot(s);
      lock.release();
    } else {
      std::lock_guard<std::mutex> lock(audit_mutex, std::adopt_lock);
      slots.at(s).admitted = false;
      check(s, "release");
    }
  }
  // Without drafting, only forced prompt windows need a commit. GDP advances in place;
  // the slot cannot run or be checkpointed until the whole window commits.
  void commit(uint32_t s, uint32_t pos, uint32_t n) override {
    const CommitRun run{n, pos, s, 0};
    commit_runs(&run, 1);
  }
  void commit_runs(const CommitRun *runs, uint32_t n) override {
    auto lock = audit_lock();
    if (!runs || !n || n > STEP_MAX_ROWS) throw std::invalid_argument("invalid Nano commit");
    for (uint32_t i = 0; i < n; ++i) {
      const auto &r = runs[i];
      const auto &s = slots.at(r.slot);
      if (!s.pending || s.pending != r.n || s.position != r.pos0 || s.row0 != r.row0)
        throw std::invalid_argument("expected a full Nano prompt window");
      for (uint32_t j = 0; j < i; ++j)
        if (runs[j].slot == r.slot) throw std::invalid_argument("duplicate Nano commit slot");
    }
    for (uint32_t i = 0; i < n; ++i) {
      auto &s = slots[runs[i].slot];
      s.position += s.pending;
      s.pending = 0;
    }
  }
  void set_pages(uint32_t s, uint32_t first, const uint32_t *p, uint32_t n) override {
    auto lock = audit_lock();
    mixers.set_pages(s, first, p, n);
  }
  uint32_t kv_pages() const override { return mixers.kv_pages(); }
  uint32_t pages_per_slot() const override { return mixers.pages_per_slot(); }
  void copy_cells(uint32_t from, uint32_t to, uint32_t cells) override {
    auto lock = audit_lock();
    mixers.copy_page(to, from, cells);
  }
  void kv_need(uint32_t used, uint32_t) override {
    if (used > kv_pages()) unsupported();
  }
  void kv_ahead() override {}
  void kvs_drop(uint32_t, uint32_t) override {}
  uint32_t prompt_chunk() const override { return capacity; }
  uint32_t fetch_rows() const override { return capacity; }
  uint32_t decode_weight() const override { return 1; }
  const LoadInfo &info() const override { return load; }
  const StepStats &last_stats() const override { return stats; }
  uint32_t experts_cached() const override { return load.experts_per_layer; }
  uint32_t experts_floor() const override { return experts_cached(); }
  NgramStats ngram_stats() const override { return {}; }
  void note_prompt_routing() override {}
  uint32_t swap_round(uint32_t, bool) override { unsupported(); }
  bool swaps_ready() const override { return true; }
  bool swaps_settled() const override { return true; }
  void set_images(uint32_t, const Image *, uint32_t n) override {
    if (n) unsupported();
  }
  uint32_t image_tokens_max() const override { return 0; }
  ImageShape image_shape() const override { return {}; }
  bool drafting() const override { return false; }
  bool dflash() const override { return false; }
  uint32_t draft_max_default() const override { return 0; }
  uint32_t draft_max_cap() const override { return 0; }
  Batch mtp_catchup(const StepIn *, uint32_t, const std::vector<uint32_t> &, const uint32_t *) override {
    unsupported();
  }
  Candidates mtp_draft(uint32_t, uint32_t, int32_t, uint32_t) override { unsupported(); }
  Batch mtp_drafts(const StepIn *, uint32_t, const uint32_t *) override { unsupported(); }
  Batch mtp_catchup_prompt(const StepIn *, uint32_t, uint32_t, const std::vector<uint32_t> &) override {
    unsupported();
  }
  std::vector<Batch> df_pass(const StepIn *, uint32_t, const DraftBlock *, uint32_t) override { unsupported(); }
  void df_context_prompt(const StepIn *, uint32_t, uint32_t) override { unsupported(); }
  void draft_start(uint32_t, uint32_t) override { unsupported(); }
  uint64_t slot_state_bytes() override { return mixers.checkpoint_bytes() + sizeof(uint32_t); }
  void save_slot(uint32_t s, uint8_t *dst) override {
    if (slots.at(s).pending) throw std::invalid_argument("uncommitted Nano window");
    const auto position = slots[s].position;
    mixers.save(s, dst);
    std::memcpy(dst + mixers.checkpoint_bytes(), &position, sizeof(position));
  }
  void load_slot(uint32_t s, const uint8_t *src) override {
    auto lock = audit_lock();
    if (!src || slots.at(s).pending) throw std::invalid_argument("invalid Nano restore");
    uint32_t position;
    std::memcpy(&position, src + mixers.checkpoint_bytes(), sizeof(position));
    if (position > context) throw std::invalid_argument("invalid Nano checkpoint position");
    mixers.load(s, src);
    slots[s].position = position;
  }
  void *alloc_pinned(size_t bytes) override { return rt.alloc_host(bytes); }
  void free_pinned(void *p) override { rt.free(p); }
  void sleep() override { unsupported(); }
  void wake() override { unsupported(); }
};
}  // namespace

std::unique_ptr<Model> open(const SafetensorsSource &src, const Options &opt) {
  const auto start = std::chrono::steady_clock::now();
  const auto w = load_weights(src);
  if (!opt.routing_profile) throw std::runtime_error("Nano requires a measured routing profile");
  const uint64_t pool = opt.kv_pages ? uint64_t(opt.kv_pages) * KV_PAGE_CELLS : uint64_t(opt.slots) * opt.max_ctx;
  if (!opt.slots || opt.max_cards != 1 || !opt.max_ctx || opt.max_ctx > 131072 || opt.max_ctx % KV_PAGE_CELLS ||
      pool < opt.max_ctx || pool > UINT32_MAX || (opt.kv_resident && opt.kv_resident < opt.max_ctx) ||
      !opt.prompt_chunk || opt.prompt_chunk > 131072 || opt.share_kv || opt.adapt_swaps ||
      !opt.mtp_dir.empty() || !opt.vision_path.empty() || !opt.candidates || opt.candidates > 64)
    unsupported();
  std::ifstream file(*opt.routing_profile);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<LayerPlan> plan;
  std::vector<uint32_t> counts;
  const auto pattern = src.params.at("hybrid_layer_pattern").get<std::string>();
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != 'E') continue;
    LayerPlan p{};
    file >> p.layer >> p.gpu >> p.host >> p.disk;
    if (p.layer != i - 1) throw std::runtime_error("Nano placement layer mismatch");
    plan.push_back(p);
    for (uint32_t id = 0; id < Router::experts; ++id) file >> counts.emplace_back();
  }
  file.exceptions(std::ios::badbit);
  if (!(file >> std::ws).eof()) throw std::runtime_error("trailing Nano routing profile entries");
  apply_placement(plan, counts);
  auto model = std::make_unique<Nano>(src, opt, w, plan);
  model->elapsed(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  return model;
}
}  // namespace engine::nemochonk
