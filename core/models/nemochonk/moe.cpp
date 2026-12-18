#include "models/nemochonk/moe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

#include "models/nemochonk/experts.h"
#include "models/nemochonk/ffn.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/staging.h"

namespace engine::nemochonk {
namespace {
using Clock = std::chrono::steady_clock;
constexpr auto E = Router::E, D = Router::latent, K = Router::used, N = Router::experts;

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

// Union the CPU and read intervals first: a read may complete while an arena expert runs.
double overlap(MissStats &stats, Clock::time_point begin, Clock::time_point end) {
  auto &all = stats.cpu;
  all.insert(all.end(), stats.disk.begin(), stats.disk.end());
  std::sort(all.begin(), all.end(), [](auto a, auto b) { return a.begin < b.begin; });
  double total = 0;
  for (auto i : all) {
    const auto start = std::max(begin, i.begin), stop = std::min(end, i.end);
    if (start < stop) total += ms(stop - start);
    begin = std::max(begin, stop);
  }
  return total;
}

struct RouteCounts {
  struct Layer {
    std::array<uint64_t, N> prompt{}, decode{};
  };
  std::string path;
  std::map<uint32_t, Layer> layers;

  explicit RouteCounts(const char *file) : path(file) {}
  ~RouteCounts() {
    auto *f = std::fopen(path.c_str(), "w");
    if (!f) {
      std::perror(path.c_str());
      return;
    }
    std::fprintf(f, "# layer\texpert\tprompt\tdecode\n");
    for (const auto &[layer, rows] : layers) {
      for (uint32_t e = 0; e < N; ++e) {
        if (rows.prompt[e] || rows.decode[e])
          std::fprintf(f, "%u\t%u\t%" PRIu64 "\t%" PRIu64 "\n", layer, e, rows.prompt[e], rows.decode[e]);
      }
    }
    const bool failed = std::ferror(f);
    if (std::fclose(f) || failed) std::fprintf(stderr, "cannot write route counts to %s\n", path.c_str());
  }
};

struct Buffers {
  ze::Runtime &rt;
  uint32_t card;
  std::vector<void *> ptrs;
  template <class T> T *alloc(size_t n, bool host = false) {
    auto *p = host ? rt.alloc_host(n * sizeof(T)) : rt.alloc_device(card, n * sizeof(T));
    ptrs.push_back(p);
    return static_cast<T *>(p);
  }
  ~Buffers() {
    for (auto *p : ptrs) rt.free(p);
  }
};
}  // namespace

MoeTimes &MoeTimes::operator+=(const MoeTimes &layer) {
  gpu += layer.gpu;
  host += layer.host;
  disk += layer.disk;
  gpu_bytes += layer.gpu_bytes;
  host_bytes += layer.host_bytes;
  disk_bytes += layer.disk_bytes;
  gpu_ms += layer.gpu_ms;
  cpu_ms += layer.cpu_ms;
  read_ms += layer.read_ms;
  wait_ms += layer.wait_ms;
  overlap_ms += layer.overlap_ms;
  read_overlap_ms += layer.read_overlap_ms;
  join_ms += layer.join_ms;
  wall_ms += layer.wall_ms;
  staged_host += layer.staged_host;
  staged_disk += layer.staged_disk;
  stage_batches += layer.stage_batches;
  copy_bytes += layer.copy_bytes;
  copy_ms += layer.copy_ms;
  read_copy_overlap_ms += layer.read_copy_overlap_ms;
  stage_wait_ms += layer.stage_wait_ms;
  staged_gpu_ms += layer.staged_gpu_ms;
  return *this;
}

struct Moe::Impl {
  Router router;
  Residency &weights;
  uint32_t cap;
  Buffers b;
  Pool pool;
  CpuExperts cpu{pool};
  Misses misses{cpu, weights.backing()};
  Experts gpu;
  FFN ffn{router.hc.lib, weights, router.hc.card};
  std::optional<StageBuffers> stage;
  ze::List list, resident;
  uint32_t *counts = b.alloc<uint32_t>(cap / 8, true);
  uint16_t *read = b.alloc<uint16_t>(cap * E), *norm = b.alloc<uint16_t>(cap * E);
  uint16_t *down = b.alloc<uint16_t>(cap * D), *latent = b.alloc<uint16_t>(cap * D);
  uint16_t *up = b.alloc<uint16_t>(cap * E), *shared = b.alloc<uint16_t>(cap * E);
  float *products = b.alloc<float>(cap * K * D);
  FFN::Scratch scratch{b.alloc<float>(8 * FFN::shared), b.alloc<float>(8 * E), b.alloc<uint16_t>(8 * FFN::shared)};
  Router::Selection gate{b.alloc<float>(cap * N), b.alloc<int32_t>(cap * K), b.alloc<float>(cap * K)};
  int32_t *ids = b.alloc<int32_t>(cap * K, true);
  uint8_t *on_host = b.alloc<uint8_t>(cap * K, true);
  uint16_t *input = b.alloc<uint16_t>(D, true);
  float *host = b.alloc<float>(K * D, true);
  uint64_t *ts = b.alloc<uint64_t>(2, true);
  std::unique_ptr<RouteCounts> routes;

  Impl(ze::Runtime &rt, Router r, Residency &w, uint32_t rows, unsigned threads)
      : router(r), weights(w), cap((rows + 7) / 8 * 8), b{rt, r.hc.card, {}}, pool(threads - 1),
        gpu(rt, r.hc.lib, b.card, rows), list(rt, b.card, ze::List::immediate),
        resident(rt, b.card, ze::List::regular) {
    if (const auto *path = std::getenv("NANO_ROUTE_COUNTS"); path && *path)
      routes = std::make_unique<RouteCounts>(path);
  }

  MoeTimes run(uint32_t layer, uint32_t n, const uint16_t *pre, const uint16_t *post,
               uint16_t *sum, uint16_t *output, const Routes *forced, bool prompt) {
    const auto start = Clock::now();
    auto &hc = router.hc;
    const auto prefix = "layers." + std::to_string(layer) + ".";
    auto entries = std::span(weights.experts);
    while (entries.size() >= N && entries.front().layer != layer) entries = entries.subspan(N);
    if (entries.size() < N || !n || n > cap) throw std::invalid_argument("invalid MoE layer or rows");
    entries = entries.first(N);
    for (uint32_t row = 0; row < n; row += 8) counts[row / 8] = std::min(8u, n - row);
    Router::Batch batch{n, counts, scratch.down};
    hc.read(list, n, pre, prefix + "shortcut_moe_reader", prefix + "shortcut_moe_pre_norm", read, norm);
    if (forced) {
      std::copy_n(forced->ids, n * K, ids);
      list.copy(gate.ids, ids, n * K * sizeof(int32_t));
      list.copy(gate.weights, forced->weights, n * K * sizeof(float));
    } else {
      router.gate(list, layer, batch, norm, gate);
      list.copy(ids, gate.ids, n * K * sizeof(int32_t));
      list.synchronize();
    }
    MoeTimes t;
    std::vector<Experts::Job> hits;
    std::vector<MissJob> jobs;
    const uint8_t *cache = nullptr;
    for (const auto &e : entries)
      if (e.slot == 0) cache = e.data;
    for (uint32_t j = 0; j < n * K; ++j) {
      const auto id = uint32_t(ids[j]);
      if (id >= N) throw std::runtime_error("router ID out of range");
      const auto &e = entries[id];
      on_host[j] = !prompt && e.tier != Tier::gpu;
      if (e.tier != Tier::gpu) {
        jobs.push_back({j / K, id, j % K});
        ++(e.tier == Tier::host ? t.host : t.disk);
      } else {
        hits.push_back({j / K, id, e.slot, j % K});
        ++t.gpu;
      }
    }
    std::optional<Staging> transfers;
    if (!prompt) {
      misses.submit(entries, jobs, n);
    } else if (!jobs.empty()) {
      if (!stage)
        stage.emplace(b.rt, b.card, b.alloc<uint8_t>(StageBuffers::bytes),
                      b.alloc<uint64_t>(3 * StageBuffers::batches, true));
      transfers.emplace(*stage, weights.backing(), entries, jobs, t);
    }
    router.project_input(list, layer, batch, norm, down);
    if (!prompt && !jobs.empty()) list.copy(input, down, D * sizeof(uint16_t));
    list.synchronize();
    std::future<MissStats> future;
    if (!prompt) future = misses.execute(input, host);
    // Submit the expert products and independent shared branch together. Decode needs
    // host results only when the reduction reads the missed ranks in host USM.
    resident.reset_list();
    resident.timestamp(ts);
    resident.barrier();
    gpu.record(resident, cache, n, hits, down, products, !prompt);
    resident.barrier();
    resident.timestamp(ts + 1);
    hc.read(resident, n, post, prefix + "ffn_connection.reader", prefix + "ffn_norm", read, norm);
    ffn.record(resident, layer + 1, true, n, counts, norm, scratch, shared);
    if (transfers) transfers->record(resident, gpu, n, down, products, hits.size());
    resident.close();
    const auto &card = b.rt.cards()[b.card];
    MissStats stats;
    Clock::time_point launch, join;
    if (transfers) {
      transfers->run(resident, card);
    } else {
      launch = Clock::now();
      resident.execute();
      resident.synchronize();
      join = Clock::now();
      if (future.valid()) {
        const bool pending = future.wait_for(Clock::duration::zero()) != std::future_status::ready;
        stats = future.get();
        if (pending) t.join_ms = ms(Clock::now() - join);
      }
    }
    list.launch(hc.lib.get(b.card, "router_bf16", "route_sum"),
                {products, host, on_host, gate.weights, sum}, n * D / 128, 1, 1, 128);
    router.finish(list, layer, batch, sum, latent, up);
    list.launch(hc.lib.get(b.card, "router_bf16", "route_add"), {shared, up, output}, n * E / 128, 1, 1, 128);
    list.synchronize();
    t.wall_ms = ms(Clock::now() - start);
    t.gpu_bytes = t.gpu * Experts::slot_bytes;
    t.host_bytes = t.host * Experts::slot_bytes;
    if (t.gpu) t.gpu_ms = 1000. * ((ts[1] - ts[0]) & card.timestamp_mask) / card.timer_hz;
    t.gpu_ms += t.staged_gpu_ms;
    if (!prompt) {
      t.disk_bytes = stats.disk_bytes;
      t.read_ms = 1000 * stats.disk_seconds;
      t.wait_ms = 1000 * stats.disk_wait_seconds;
      t.cpu_ms = 1000 * stats.cpu_seconds;
      for (const auto &i : stats.disk)
        t.read_overlap_ms += std::max(0., ms(std::min(i.end, join) - std::max(i.begin, launch)));
      t.overlap_ms = overlap(stats, launch, join);
    }
    if (routes) {
      auto &rows = routes->layers[layer];
      auto &selected = prompt ? rows.prompt : rows.decode;
      for (uint32_t j = 0; j < n * K; ++j) ++selected[ids[j]];
    }
    return t;
  }
};

Moe::Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads) {
  if (!capacity || capacity > 131072 || !threads) throw std::invalid_argument("invalid MoE capacity or threads");
  impl_ = std::make_unique<Impl>(rt, router, weights, capacity, threads);
}
Moe::~Moe() = default;
Router::Selection Moe::selected() const { return impl_->gate; }
MoeTimes Moe::run(uint32_t layer, uint32_t n, const uint16_t *pre, const uint16_t *post,
                  uint16_t *sum, uint16_t *output, const Routes *forced, bool prompt) {
  return impl_->run(layer, n, pre, post, sum, output, forced, prompt || n > 1);
}

}  // namespace engine::nemochonk
