#include "models/nemochonk/model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>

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

[[noreturn]] void unsupported() { throw std::runtime_error("unsupported Nano single-sequence operation"); }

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
  uint32_t context, capacity, k, position = 0;
  LoadInfo load;
  StepStats stats;
  uint16_t *residual, *shortcut, *collapsed, *norm, *block, *sum;
  uint32_t *ids, *counts, *one, *indices, *got;
  float *logits, *values;
  FFN::Scratch scratch;
  std::ofstream trace, full, predictions, times;
  std::vector<char> staging;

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

  Batch forward(uint32_t pos, const int32_t *tokens, uint32_t n, bool prompt, bool all) {
    if (!n || n > capacity || pos != position || n > context - position)
      throw std::invalid_argument("invalid Nano position or length");
    for (uint32_t i = 0; i < n; ++i)
      if (uint32_t(tokens[i]) >= V) throw std::invalid_argument("invalid Nano token");
    stats = {};
    std::vector<uint32_t> live((n + 7) / 8, 8);
    live.back() = (n - 1) % 8 + 1;
    list.copy(counts, live.data(), live.size() * 4);
    list.copy(ids, tokens, n * 4);
    hc.embed(list, n, ids, residual);
    const size_t bytes = size_t(n) * 3 * E * 2;
    for (uint32_t i = 0; i < pattern.size(); ++i) {
      const char tag = pattern[i];
      const uint32_t layer = i - (tag == 'E');
      const auto base = "layers." + std::to_string(layer) + (tag == '-' || tag == 'E' ? ".ffn" : ".attention");
      // The shortcut gate reads the residual before the preceding mixer overwrites it.
      if (pattern[i + 1] == 'E') list.copy(shortcut, residual, bytes);
      if (tag == 'E') {
        list.synchronize();
        auto t = moe.run(layer, n, shortcut, residual, sum, block, nullptr, prompt);
        stats.misses += t.host + t.disk;
        stats.layers_missed += (t.host + t.disk != 0);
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
          mixers.run(i, pos, n, prompt, norm, block);
        }
      }
      hc.write(list, n, residual, base + "_connection.writer", block);
      dump(trace, residual, bytes);
    }
    Batch result;
    for (uint32_t r = all ? 0 : n - 1; r < n; ++r) result.push_back(head(residual + size_t(r) * 3 * E, r + 1 == n));
    position += n;
    return result;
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
        mixers(rt, lib, weights, o.max_ctx, o.prompt_chunk),
        moe(rt, {hc, src.params.at("moe").at("routed_scale")}, weights, o.prompt_chunk, o.cpu_threads),
        pattern(src.params.at("hybrid_layer_pattern").get<std::string>()),
        context(o.max_ctx),
        capacity(o.prompt_chunk),
        k(o.candidates) {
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
    if (n != 1 || runs->slot) unsupported();
    return forward(runs->pos0, runs->tokens, runs->n, true, false);
  }
  Batch step(const StepIn *rows, uint32_t n, bool window, bool prompt) override {
    if (!n || (n > 1 && !(window && prompt))) unsupported();
    std::vector<int32_t> tokens;
    for (uint32_t i = 0; i < n; ++i) {
      if (rows[i].slot || rows[i].pos != position + i) unsupported();
      tokens.push_back(rows[i].token);
    }
    return forward(position, tokens.data(), n, prompt, true);
  }
  void reset_slot(uint32_t s) override {
    if (s) unsupported();
    mixers.reset();
    position = 0;
  }
  // With no speculation every row commits in forward, including short prompt windows.
  void commit(uint32_t s, uint32_t pos, uint32_t n) override {
    if (s || pos + n != position) unsupported();
  }
  void commit_runs(const CommitRun *, uint32_t) override { unsupported(); }
  void set_pages(uint32_t s, uint32_t first, const uint32_t *p, uint32_t n) override {
    if (s) unsupported();
    mixers.set_pages(first, p, n);
  }
  uint32_t kv_pages() const override { return context / KV_PAGE_CELLS; }
  uint32_t pages_per_slot() const override { return kv_pages(); }
  void copy_cells(uint32_t from, uint32_t to, uint32_t cells) override { mixers.copy_page(to, from, cells); }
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
  uint64_t slot_state_bytes() override { return mixers.checkpoint_bytes() + sizeof(position); }
  void save_slot(uint32_t s, uint8_t *dst) override {
    if (s) unsupported();
    mixers.save(dst);
    std::memcpy(dst + mixers.checkpoint_bytes(), &position, sizeof(position));
  }
  void load_slot(uint32_t s, const uint8_t *src) override {
    if (s) unsupported();
    mixers.load(src);
    std::memcpy(&position, src + mixers.checkpoint_bytes(), sizeof(position));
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
  if (opt.slots != 1 || opt.max_cards != 1 || !opt.max_ctx || opt.max_ctx > 131072 || opt.max_ctx % KV_PAGE_CELLS ||
      (opt.kv_resident && opt.kv_resident < opt.max_ctx) || opt.prompt_chunk > 131072 ||
      (opt.kv_pages && opt.kv_pages != opt.max_ctx / KV_PAGE_CELLS) || opt.share_kv || opt.adapt_swaps ||
      !opt.mtp_dir.empty() || !opt.vision_path.empty() || !opt.prompt_chunk || !opt.candidates || opt.candidates > 64)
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
