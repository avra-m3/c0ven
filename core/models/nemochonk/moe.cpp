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
#include "models/nemochonk/pair.h"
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

namespace {
struct Lane {
  Router router;
  uint32_t cap;
  Buffers b;
  Experts gpu;
  FFN ffn{router.hc.lib, router.hc.weights, b.card};
  std::optional<StageBuffers> stage;
  uint16_t *read = b.alloc<uint16_t>(cap * E), *norm = b.alloc<uint16_t>(cap * E);
  uint16_t *down = b.alloc<uint16_t>(cap * D), *latent = b.alloc<uint16_t>(cap * D);
  uint16_t *up = b.alloc<uint16_t>(cap * E), *shared = b.alloc<uint16_t>(cap * E);
  // One packet per layer: [rows,K,D] expert products followed by [rows,E] shared W2.
  float *products, *remote;
  FFN::Scratch scratch{b.alloc<float>(8 * FFN::shared), b.alloc<float>(8 * E), b.alloc<uint16_t>(8 * FFN::shared)};
  Router::Selection gate{b.alloc<float>(cap * N), b.alloc<int32_t>(cap * K), b.alloc<float>(cap * K)};
  uint64_t *ts = b.alloc<uint64_t>(2, true);

  Lane(ze::Runtime &rt, Router r, uint32_t rows, uint32_t card, bool split)
      : router(r), cap((rows + 7) / 8 * 8), b{rt, card, {}}, gpu(rt, r.hc.lib, card, rows, split),
        products(b.alloc<float>(cap * (K * D + (split ? E : 0)))),
        remote(split ? b.alloc<float>(cap * (K * D + E)) : nullptr) {
    router.hc.card = card;
  }

  StageBuffers &staging() {
    if (!stage)
      stage.emplace(b.rt, b.card, b.alloc<uint8_t>(StageBuffers::bytes / (remote ? 2 : 1)),
                    b.alloc<uint64_t>(3 * StageBuffers::batches, true));
    return *stage;
  }
};
}  // namespace

struct Moe::Impl {
  Residency &weights;
  Lane first;
  std::optional<Lane> second;
  std::optional<Pair> pair;
  std::optional<ze::List> immediate, resident;
  Buffers &b = first.b;
  uint32_t cap = first.cap;
  Pool pool;
  CpuExperts cpu{pool};
  Misses misses{cpu, weights.backing()};
  uint32_t *counts = b.alloc<uint32_t>(cap / 8, true);
  int32_t *ids = b.alloc<int32_t>(cap * K, true);
  uint8_t *on_host = b.alloc<uint8_t>(cap * K, true);
  uint16_t *input = b.alloc<uint16_t>(D, true);
  float *host = b.alloc<float>(K * D, true);
  std::unique_ptr<RouteCounts> routes;

  Impl(ze::Runtime &rt, Router r, Residency &w, uint32_t rows, unsigned threads)
      : weights(w), first(rt, r, rows, r.hc.card, !w.trunk1.empty()), pool(threads - 1) {
    if (!w.trunk1.empty()) {
      second.emplace(rt, r, rows, 1, true);
      pair.emplace(rt, r.hc.lib, 1);
    } else {
      immediate.emplace(rt, b.card, ze::List::immediate);
      resident.emplace(rt, b.card, ze::List::regular);
    }
    if (const auto *path = std::getenv("NANO_ROUTE_COUNTS"); path && *path)
      routes = std::make_unique<RouteCounts>(path);
  }

  struct IO {
    const uint16_t *pre, *post;
    uint16_t *sum, *output;
  };
  MoeTimes run(uint32_t layer, uint32_t n, std::span<const IO> io, const Routes *forced, bool prompt) {
    const auto start = Clock::now();
    if (io.size() != (pair ? 2u : 1u)) throw std::invalid_argument("Nano MoE card count mismatch");
    auto lane = [&](uint32_t c) -> Lane & { return c ? *second : first; };
    auto batch = [&](Lane &l) { return Router::Batch{n, counts, l.scratch.down}; };
    auto record = [&](auto fn) {
      if (pair) pair->begin();
      for (uint32_t c = 0; c < io.size(); ++c)
        fn(c, lane(c), pair ? pair->list(c) : *immediate);
      if (pair) pair->run();
      else immediate->synchronize();
    };
    const auto prefix = "layers." + std::to_string(layer) + ".";
    auto entries = std::span(weights.experts);
    while (entries.size() >= N && entries.front().layer != layer) entries = entries.subspan(N);
    if (entries.size() < N || !n || n > cap) throw std::invalid_argument("invalid MoE layer or rows");
    entries = entries.first(N);
    for (uint32_t row = 0; row < n; row += 8) counts[row / 8] = std::min(8u, n - row);
    if (forced) std::copy_n(forced->ids, n * K, ids);
    record([&](uint32_t c, Lane &l, ze::List &list) {
      l.router.hc.read(list, n, io[c].pre, prefix + "shortcut_moe_reader", prefix + "shortcut_moe_pre_norm",
                       l.read, l.norm);
      if (forced) {
        list.copy(l.gate.ids, ids, n * K * sizeof(int32_t));
        list.copy(l.gate.weights, forced->weights, n * K * sizeof(float));
      } else {
        l.router.gate(list, layer, batch(l), l.norm, l.gate);
        if (!c) list.copy(ids, l.gate.ids, n * K * sizeof(int32_t));
      }
    });
    MoeTimes t;
    std::vector<Experts::Job> hits;
    std::vector<MissJob> jobs;
    std::array<const uint8_t *, 2> cache{};
    for (const auto &e : entries)
      if (e.slot == 0) cache = {e.data, e.data1};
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
      transfers.emplace(first.staging(), weights.backing(), entries, jobs, t, second ? &second->staging() : nullptr);
    }
    record([&](uint32_t c, Lane &l, ze::List &list) {
      l.router.project_input(list, layer, batch(l), l.norm, l.down);
      if (!c && !prompt && !jobs.empty()) list.copy(input, l.down, D * sizeof(uint16_t));
    });
    std::future<MissStats> future;
    if (!prompt) future = misses.execute(input, host);
    auto finish = [&](uint32_t c, Lane &l, ze::List &list) {
      auto &hc = l.router.hc;
      auto *p0 = c ? l.remote : l.products, *p1 = c ? l.products : l.remote;
      list.launch(hc.lib.get(hc.card, "router_bf16", "route_sum"),
                  {p0, p1, host, on_host, l.gate.weights, io[c].sum}, n * D / 128, 1, 1, 128);
      l.router.finish(list, layer, batch(l), io[c].sum, l.latent, l.up);
      list.launch(hc.lib.get(hc.card, "router_bf16", "route_add"), {l.shared, l.up, io[c].output},
                  n * E / 128, 1, 1, 128);
    };
    // Submit the expert products and independent shared branch together. Decode needs
    // host results only when the reduction reads the missed ranks in host USM.
    const bool finish_in_pair = pair && (prompt || jobs.empty());
    if (pair) pair->begin();
    else resident->reset_list();
    for (uint32_t c = 0; c < io.size(); ++c) {
      auto &l = lane(c);
      auto &list = pair ? pair->list(c) : *resident;
      list.timestamp(l.ts);
      list.barrier();
      l.gpu.record(list, cache[c], n, hits, l.down, l.products, !prompt);
      list.barrier();
      list.timestamp(l.ts + 1);
      l.router.hc.read(list, n, io[c].post, prefix + "ffn_connection.reader", prefix + "ffn_norm", l.read, l.norm);
      if (pair)
        l.ffn.record_partial(list, layer + 1, true, n, counts, l.norm, l.scratch, l.products + n * K * D);
      else
        l.ffn.record(list, layer + 1, true, n, counts, l.norm, l.scratch, l.shared);
      if (transfers) transfers->record(list, l.gpu, n, l.down, l.products, hits.size(), c);
      if (pair) {
        pair->exchange(c, 0, lane(1 - c).remote, l.products, size_t(n) * (K * D + E) * sizeof(float));
        const auto offset = n * K * D;
        list.launch(l.router.hc.lib.get(c, "common", "sum_pair_bf16"),
                    {(c ? l.remote : l.products) + offset, (c ? l.products : l.remote) + offset, l.shared},
                    n * E / 64, 1, 1, 64);
        if (finish_in_pair) finish(c, l, list);
      }
    }
    if (!pair) resident->close();
    const auto &card = b.rt.cards()[b.card];
    MissStats stats;
    Clock::time_point launch, join;
    if (transfers) {
      if (pair) {
        pair->close();
        transfers->run(pair->list(0), card, &pair->list(1), &pair->events());
      } else {
        transfers->run(*resident, card);
      }
    } else {
      launch = Clock::now();
      if (pair) pair->run();
      else {
        resident->execute();
        resident->synchronize();
      }
      join = Clock::now();
      if (future.valid()) {
        const bool pending = future.wait_for(Clock::duration::zero()) != std::future_status::ready;
        stats = future.get();
        if (pending) t.join_ms = ms(Clock::now() - join);
      }
    }
    if (!finish_in_pair) record(finish);
    t.wall_ms = ms(Clock::now() - start);
    t.gpu_bytes = t.gpu * Experts::slot_bytes;
    t.host_bytes = t.host * Experts::slot_bytes;
    for (uint32_t c = 0; t.gpu && c < io.size(); ++c) {
      const auto &dev = b.rt.cards()[lane(c).b.card];
      const auto *ts = lane(c).ts;
      const double elapsed = 1000. * ((ts[1] - ts[0]) & dev.timestamp_mask) / dev.timer_hz;
      t.gpu_ms = std::max(t.gpu_ms, elapsed);
      if (auto *p = PairProfile::active) p->lanes[c].expert_ms += elapsed;
    }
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
Router::Selection Moe::selected(uint32_t card) const {
  if (card == 0) return impl_->first.gate;
  if (card == 1 && impl_->second) return impl_->second->gate;
  throw std::invalid_argument("invalid Nano router card");
}
MoeTimes Moe::run(uint32_t layer, uint32_t n, const uint16_t *pre, const uint16_t *post,
                  uint16_t *sum, uint16_t *output, const Routes *forced, bool prompt) {
  const Impl::IO io[] = {{pre, post, sum, output}};
  return impl_->run(layer, n, io, forced, prompt || n > 1);
}
MoeTimes Moe::run_pair(uint32_t layer, uint32_t n, const uint16_t *pre0, const uint16_t *pre1,
                       const uint16_t *post0, const uint16_t *post1, uint16_t *sum0, uint16_t *sum1,
                       uint16_t *output0, uint16_t *output1, const Routes *forced, bool prompt) {
  const Impl::IO io[] = {{pre0, post0, sum0, output0}, {pre1, post1, sum1, output1}};
  return impl_->run(layer, n, io, forced, prompt || n > 1);
}

}  // namespace engine::nemochonk
