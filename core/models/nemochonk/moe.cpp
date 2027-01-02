#include "models/nemochonk/moe.h"
#include "models/nemochonk/receive.h"
#include "models/nemochonk/rows.h"
#include "step.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cpu/doorbell.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/ffn.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/pair.h"
#include "models/nemochonk/staging.h"
#include "models/nemochonk/submission.h"
#include "models/shared/expert_movement.h"
#include "models/shared/expert_transfer.h"
#include "models/shared/kernel_layout.h"
#include "models/shared/event_decode.h"

namespace engine::nemochonk {
namespace {
using Clock = std::chrono::steady_clock;
constexpr auto E = Router::E, D = Router::latent, K = Router::used, N = Router::experts;
static_assert(Moe::max_capacity <= UINT32_MAX / (K * D + E), "MoE packet offsets must fit in 32 bits");

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

void measure_misses(MoeTimes &t, const MissStats &stats, Clock::time_point begin, Clock::time_point end) {
  t.disk_bytes = stats.disk_bytes;
  t.read_ms = 1000 * stats.disk_seconds;
  t.wait_ms = 1000 * stats.disk_wait_seconds;
  t.cpu_ms = 1000 * stats.cpu_seconds;
  // Each pool runs one batch at a time. Merge both ordered streams so a read
  // concurrent with an arena product contributes only once to the union.
  auto cpu = stats.cpu.begin(), disk = stats.disk.begin();
  auto covered = begin;
  while (cpu != stats.cpu.end() || disk != stats.disk.end()) {
    const bool read = cpu == stats.cpu.end() || (disk != stats.disk.end() && disk->begin < cpu->begin);
    const auto i = read ? *disk++ : *cpu++;
    const auto start = std::max(begin, i.begin), stop = std::min(end, i.end);
    if (read && start < stop) t.read_overlap_ms += ms(stop - start);
    if (std::max(start, covered) < stop) t.overlap_ms += ms(stop - std::max(start, covered));
    covered = std::max(covered, stop);
  }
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
  ~Buffers() noexcept {
    for (auto *p : ptrs) rt.release(p, "Nano MoE buffer");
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
constexpr uint32_t short_chunk = 1024, rare_rows = 3;  // ADR-0072

struct Lane {
  Router router;
  uint32_t cap;
  Buffers b;
  Experts gpu;
  FFN ffn{router.hc.lib, router.hc.weights, b.card};
  StageBuffers stage;
  uint16_t *read = b.alloc<uint16_t>(cap * E), *norm = b.alloc<uint16_t>(cap * E);
  uint16_t *down = b.alloc<uint16_t>(cap * D), *latent = b.alloc<uint16_t>(cap * D);
  uint16_t *up = b.alloc<uint16_t>(cap * E), *shared = b.alloc<uint16_t>(cap * E);
  // One packet per layer: [rows,K,D] expert products followed by [rows,E] shared W2.
  float *products, *remote;
  float *outgoing = nullptr;
  FFN::Scratch scratch{b.alloc<uint16_t>(FFN::tile * FFN::shared)};
  Router::Selection gate{b.alloc<float>(cap * N), b.alloc<int32_t>(cap * K), b.alloc<float>(cap * K)};
  uint64_t *ts = b.alloc<uint64_t>(2, true);

  Lane(ze::Runtime &rt, Router r, uint32_t rows, uint32_t card, bool split)
      : Lane(rt, r, rows, card, split, StageBuffers::batches(r.hc.weights.backing().capacity())) {}

  Lane(ze::Runtime &rt, Router r, uint32_t rows, uint32_t card, bool split, uint32_t batches)
      : router(r), cap((rows + 7) / 8 * 8), b{rt, card, {}},
        gpu(rt, r.hc.lib, card, cap, split, r.hc.weights.parts.cut),
        stage(rt, card, b.alloc<uint8_t>(StageBuffers::slots * r.hc.weights.parts.bytes(card)),
              b.alloc<uint64_t>(3 * batches, true), batches, r.hc.weights.parts),
        products(b.alloc<float>(cap * (K * D + (split ? E : 0)))),
        remote(nullptr) {
    router.hc.card = card;
    if (!split) return;
    if (r.hc.lib.peer_access()) {
      remote = static_cast<float *>(rt.alloc_usm(card, size_t(cap) * (K * D + E) * sizeof(float)));
      b.ptrs.push_back(remote);
    } else {
      // Prompt sends reduced rows; decode sends every rank for at most kRows.
      remote = b.alloc<float>(std::max(cap * (D + E), kRows * (K * D + E)), true);
      outgoing = b.alloc<float>(cap * (D + E));
    }
  }

  float *prompt_packet(uint32_t n) const {
    // With peer access the unused tail of the receive buffer is device scratch.
    return outgoing ? outgoing : remote + size_t(n) * (D + E);
  }
};
}  // namespace

struct Moe::Impl {
  struct Packet {
    uint32_t slots[N];
    int32_t ids[kRows * K], forced_ids[kRows * K];
    float forced_weights[kRows * K];
    uint16_t input[kRows * D];
    alignas(64) uint32_t request, answer, stuck[2];
    float output[kRows * K * D];
    uint64_t ticks[2][6];
  };
  static_assert(sizeof(Packet) <= 256 * 1024);  // engine/models/nemochonk/memory.py
  struct Layer {
    std::span<const ResidentExpert> entries;
    const uint8_t *cache[2]{};
    MoeTimes times;
    bool timed = false;
  };
  std::array<Layer, layers> plan{};
  Packet *packets = nullptr;
  Residency &weights;
  std::optional<ze::EventPool> miss_events;
  Lane first;
  std::optional<Lane> second;
  std::optional<Pair> pair;
  std::optional<ze::List> immediate, resident;
  Buffers &b = first.b;
  uint32_t cap = first.cap;
  Pool pool;
  CpuExperts cpu{pool};
  Misses misses{cpu, weights.backing(), weights.split_host, weights.parts.cut};
  uint32_t *counts = b.alloc<uint32_t>(cap / 8, true);
  uint32_t *ntok = b.alloc<uint32_t>(1, true);
  uint32_t *ffn_counts = b.alloc<uint32_t>(FFN::tile_count(cap), true);
  int32_t *ids = b.alloc<int32_t>(cap * K, true);
  uint8_t *on_host = b.alloc<uint8_t>(cap * K, true);
  uint32_t host_rows;
  uint16_t *input = b.alloc<uint16_t>(host_rows * D, true);
  float *host = b.alloc<float>(host_rows * K * D, true);
  bool rare_on_cpu;
  std::unique_ptr<RouteCounts> routes;
  uint32_t *draft_slots = nullptr;
  std::vector<float> *use_ = nullptr, *prompt_use_ = nullptr;
  std::vector<uint32_t> *profile_ = nullptr;
  std::array<std::optional<ze::List>, 2> swap_copy;
  // One bank can still serve decode while its host slots move into the arena.
  std::array<std::vector<uint8_t *>, 2> swap_stage;
  uint32_t bank = 0;
  bool selectable = false;
  std::vector<shared::SwapChoice> choices;
  struct Move {
    ResidentExpert *entry;
    uint8_t *dest;
  };
  std::vector<Move> moves;
  struct Victim { uint32_t layer, id; uint8_t *dest; };
  std::vector<Victim> evictions;
  struct Refill {
    ResidentExpert *entry;
    uint32_t layer, slot;
    uint8_t *first, *second;
  };
  std::vector<Refill> refills;
  shared::ExpertMovement movement;
  void settle_moves() {
    movement.join_move();
    for (auto [entry, dest] : moves) entry->data = dest;
    moves.clear();
  }
  void copy_lists() {
    for (uint32_t c = 0; c < (second ? 2u : 1u); ++c)
      if (!swap_copy[c]) swap_copy[c].emplace(b.rt, c, ze::List::immediate, true);
  }
  void wait_copy(size_t rank) { shared::wait_expert_copy(*swap_copy[rank]); }
  void read_slots(auto issue) {
    const uint32_t cards = second ? 2 : 1;
    const size_t bytes = weights.parts.bytes(0);
    shared::ExpertMovement::transfer(cards, [&] {
      issue([&](const ResidentExpert &e, uint8_t *dst) {
        swap_copy[0]->copy(dst, e.data, bytes);
        if (second) swap_copy[1]->copy(dst + bytes, e.data1, weights.parts.bytes(1));
      });
    }, [&](size_t c) { wait_copy(c); });
  }
  // Each borrowed GPU slot releases one lower-tier position. A null position is on disk.
  std::array<std::vector<uint8_t *>, layers> borrowed;
  auto &scratch(size_t count) {
    auto &stage = swap_stage[bank];
    while (stage.size() < count) stage.push_back(b.alloc<uint8_t>(Experts::slot_bytes, true));
    return stage;
  }
  std::array<const uint8_t *, 2> draft_cache{};
  uint32_t full_stage_slots = 0;
  struct Prefetch {
    uint32_t layer = UINT32_MAX, n = 0;
    uint32_t gpu_asg = 0, host_asg = 0, staged_host = 0;
    std::vector<Experts::Job> hits, staged;
    std::vector<const ResidentExpert *> to_copy;
    std::array<MissStats::Interval, 2> copies{};
    std::future<void> copy_done;
    bool active = false;
  };
  Prefetch prefetched;

  Impl(ze::Runtime &rt, Router r, Residency &w, uint32_t rows, unsigned threads, bool rare)
      : weights(w), first(rt, r, rows, r.hc.card, !w.trunk1.empty()), pool(threads - 1),
        host_rows(w.trunk1.empty() ? std::min(cap, rare ? short_chunk : kRows) : 1),
        rare_on_cpu(rare && w.trunk1.empty()) {
    first.scratch.ntok = ffn_counts;
    if (!w.trunk1.empty()) {
      second.emplace(rt, r, rows, 1, true);
      second->scratch.ntok = ffn_counts;
      pair.emplace(rt, r.hc.lib, 1);
      if (w.banks.size() == layers && w.experts.size() == w.banks.experts()) {
        if (!rt.cards()[0].host_flag_polling || !rt.cards()[1].host_flag_polling)
          miss_events.emplace(rt, 2 * layers);
        packets = b.alloc<Packet>(layers, true);
        uint32_t max_host = 0, max_disk = 0;
        for (uint32_t i = 0; i < layers; ++i) {
          if (!w.owns(i)) continue;
          auto &p = plan[i];
          p.entries = w.row(i);
          uint32_t hcount = 0, dcount = 0;
          for (const auto &e : p.entries) {
            packets[i].slots[e.id] = e.slot;
            if (e.tier == Tier::host) ++hcount;
            else if (e.tier == Tier::disk) ++dcount;
            if (e.slot == 0) {
              p.cache[0] = e.data;
              p.cache[1] = e.data1;
            }
          }
          // A VM layer with no resident expert can gain slot zero after the list is recorded.
          if (w.vm_backed() && !p.cache[0])
            for (unsigned c = 0; c < 2; ++c) p.cache[c] = w.vm_cache_regions(c).at(i).va;
          max_host = std::max(max_host, hcount);
          max_disk = std::max(max_disk, dcount);
        }
        if (StageBuffers::fits(max_host, max_disk)) full_stage_slots = max_host;
      }
      if (w.draft_experts.size() == N) {
        draft_slots = b.alloc<uint32_t>(N, true);
        for (const auto &e : w.draft_experts) {
          draft_slots[e.id] = e.slot;
          if (e.slot == 0) {
            draft_cache[0] = e.data;
            draft_cache[1] = e.data1;
          }
        }
      }
    } else {
      immediate.emplace(rt, b.card, ze::List::immediate);
      resident.emplace(rt, b.card, ze::List::regular);
    }
    if (const auto *path = std::getenv("NANO_ROUTE_COUNTS"); path && *path)
      routes = std::make_unique<RouteCounts>(path);
  }

  void finish(uint32_t layer, uint32_t n, uint32_t c, Lane &l, ze::List &list, IO io,
              const float *answers, const uint8_t *mask) {
    auto &hc = l.router.hc;
    auto *p0 = c ? l.remote : l.products, *p1 = c ? l.products : l.remote;
    list.launch(hc.lib.get(hc.card, "router_bf16", "route_sum"),
                {p0, p1, answers, mask, l.gate.weights, io.sum}, n * D / 128, 1, 1, 128);
    l.router.finish(list, layer, batch(n), io.sum, l.latent, l.up);
    list.launch(hc.lib.get(hc.card, "router_bf16", "route_add"), {l.shared, l.up, io.output},
                n * E / 128, 1, 1, 128);
  }
  void prefetch_gate(ze::List &list, uint32_t c, uint32_t layer, uint32_t n, const uint16_t *pre,
                     bool norm_ready = false) {
    if (!pair || !n || n > cap || !full_stage_slots) return;
    if (c == 0) {
      FFN::set_counts(n, counts, ffn_counts);
      *ntok = n;
    }
    auto &l = c ? *second : first;
    const auto prefix = layer_prefix(layer);
    const auto bch = batch(n);
    if (!norm_ready)
      l.router.hc.read(list, n, pre, prefix + "shortcut_moe_reader", prefix + "shortcut_moe_pre_norm", nullptr, l.norm);
    l.router.gate(list, layer, bch, l.norm, l.gate);
    if (!c) list.copy(ids, l.gate.ids, n * K * sizeof(int32_t));
    l.router.project_input(list, layer, bch, l.norm, l.down);
  }

  void prefetch_stage(uint32_t layer, uint32_t n) {
    if (prefetched.copy_done.valid()) prefetched.copy_done.get();
    prefetched.active = false;
    if (!pair || !n || n > cap || !full_stage_slots) return;
    auto entries = weights.checkpoint_row(layer).row(std::span(weights.experts));
    if (entries.empty()) return;
    prefetched.hits.clear();
    prefetched.staged.clear();
    prefetched.to_copy.clear();
    prefetched.gpu_asg = prefetched.host_asg = prefetched.staged_host = 0;
    std::array<uint32_t, N> host_pos;
    host_pos.fill(UINT32_MAX);
    for (uint32_t j = 0; j < n * K; ++j) {
      const auto id = uint32_t(ids[j]);
      if (id >= N) throw std::runtime_error("router ID out of range");
      const auto &e = entries[id];
      if (e.tier == Tier::disk) return;
      if (e.tier == Tier::gpu) {
        prefetched.hits.push_back({j / K, id, e.slot, j % K});
        ++prefetched.gpu_asg;
      } else {
        auto &pos = host_pos[id];
        if (pos == UINT32_MAX) {
          if (prefetched.to_copy.size() >= full_stage_slots) return;
          pos = uint32_t(prefetched.to_copy.size());
          prefetched.to_copy.push_back(&e);
        }
        prefetched.staged.push_back({j / K, id, pos, j % K});
        ++prefetched.host_asg;
      }
    }
    prefetched.layer = layer;
    prefetched.n = n;
    prefetched.staged_host = uint32_t(prefetched.to_copy.size());
    if (!prefetched.to_copy.empty()) {
      auto &s0 = first.stage;
      auto &s1 = second->stage;
      ZE_CHECK(zeEventHostReset(s0.events[0]));
      ZE_CHECK(zeEventHostReset(s1.events[0]));
      prefetched.copy_done = std::async(std::launch::async, [this, &s0, &s1] {
        copy_pair(pool, [&](uint64_t c) {
          const auto bytes = weights.parts.bytes(c);
          auto &s = c ? s1 : s0;
          prefetched.copies[c].begin = Clock::now();
          for (size_t pos = 0; pos < prefetched.to_copy.size(); ++pos) {
            const auto *e = prefetched.to_copy[pos];
            s.copy.copy(s.weights + pos * bytes, e->data + weights.parts.offset(c), bytes);
          }
        }, [&](uint64_t c) {
          (c ? s1 : s0).copy.synchronize();
          prefetched.copies[c].end = Clock::now();
        });
      });
    }
    prefetched.active = true;
  }

  void note_routes(uint32_t layer, uint32_t n, bool prompt) {
    auto *counts = prompt ? prompt_use_ : use_;
    if (!counts && !(prompt && profile_)) return;
    const auto range = weights.checkpoint_row(layer);
    if (prompt && profile_) {
      auto row = range.row(std::span(*profile_));
      for (uint32_t j = 0; j < n * K; ++j) ++row[ids[j]];
    }
    if (counts) shared::note_routing_ids(*counts, range, ids, n * K, 1.0f);
  }

  MoeTimes run_prefetched(uint32_t layer, uint32_t n, std::span<const IO> io) {
    const auto start = Clock::now();
    prefetched.active = false;
    auto lane = [&](uint32_t c) -> Lane & { return c ? *second : first; };
    const auto prefix = layer_prefix(layer);
    auto entries = weights.checkpoint_row(layer).row(std::span(weights.experts));
    std::array<const uint8_t *, 2> cache{};
    for (const auto &e : entries)
      if (e.slot == 0) cache = {e.data, e.data1};
    MoeTimes t;
    t.gpu = prefetched.gpu_asg;
    t.host = prefetched.host_asg;
    t.staged_host = prefetched.staged_host;
    t.copy_bytes = t.staged_host * Experts::slot_bytes;
    pair->begin();
    for (uint32_t c = 0; c < 2; ++c) {
      auto &l = lane(c);
      auto &list = pair->list(c);
      auto &hc = l.router.hc;
      list.timestamp(l.ts);
      list.barrier();
      l.gpu.record(list, cache[c], n, prefetched.hits, l.down, l.products, false, 0);
      list.barrier();
      list.timestamp(l.ts + 1);
      list.barrier();
      hc.read(list, n, io[c].post, prefix + "ffn_connection.reader", prefix + "ffn_norm", nullptr, l.norm);
      auto *out_pkt = l.prompt_packet(n);
      const bool shared_y2 = pair->peer_access() && l.scratch.peer_prompt(n);
      l.ffn.record_partial(list, layer + 1, true, n, counts, l.norm, l.scratch, out_pkt + size_t(n) * D,
                           shared_y2 ? lane(1 - c).remote + size_t(n) * D : nullptr);
      if (!prefetched.staged.empty()) {
        auto &st = l.stage;
        list.timestamp(st.ticks);
        list.wait({st.events[0]});
        list.timestamp(st.ticks + 1);
        list.barrier();
        l.gpu.record(list, st.weights, n, prefetched.staged, l.down, l.products, false, prefetched.hits.size());
        list.barrier();
        list.timestamp(st.ticks + 2);
        list.barrier();
      }
      list.launch(hc.lib.get(c, "router_bf16", "route_sum_local"),
                  {l.products, l.gate.weights, out_pkt}, n * D / 128, 1, 1, 128);
      pair->exchange(c, 0, lane(1 - c).remote, out_pkt,
                     size_t(n) * (shared_y2 ? D : (D + E)) * sizeof(float));
      auto *p0 = c ? l.remote : out_pkt, *p1 = c ? out_pkt : l.remote;
      if (((n * D) & 255u) == 0)
        list.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16_v4"), {p0, p1, io[c].sum}, n * D / 256, 1, 1, 64);
      else
        list.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16"), {p0, p1, io[c].sum}, n * D / 64, 1, 1, 64);
      list.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16_v4"),
                  {p0 + size_t(n) * D, p1 + size_t(n) * D, l.shared}, n * E / 256, 1, 1, 64);
      l.router.finish(list, layer, batch(n), io[c].sum, l.latent, l.up);
      list.launch(hc.lib.get(c, "router_bf16", "route_add"), {l.shared, l.up, io[c].output},
                  n * E / 128, 1, 1, 128);
    }
    pair->close();
    const bool copying = prefetched.copy_done.valid();
    unsigned signalled = 0;
    auto ready = [&](unsigned c) { return zeEventHostSignal(lane(c).stage.events[0]); };
    Clock::time_point launch;
    auto compute = [&](unsigned c) -> ze::List & {
      if (!c) launch = Clock::now();
      return pair->list(c);
    };
    submit_lists(&pair->events(), 2, compute, [&] {
      if (!copying) return;
      prefetched.copy_done.get();
      for (; signalled < 2; ++signalled) ZE_CHECK(ready(signalled));
    }, [&](unsigned submitted) {
      if (!copying) return true;
      if (prefetched.copy_done.valid()) prefetched.copy_done.wait();
      bool ok = true;
      for (; signalled < submitted; ++signalled)
        if (ready(signalled) != ZE_RESULT_SUCCESS) ok = false;
      return ok;
    });
    pair->wait();
    const auto join = Clock::now();
    if (copying) {
      t.stage_batches = 1;
      measure_prefetch(t, prefetched.copies, {launch, join});
    }
    t.wall_ms = ms(join - start);
    t.gpu_bytes = t.gpu * Experts::slot_bytes;
    t.host_bytes = t.host * Experts::slot_bytes;
    for (uint32_t c = 0; (t.gpu || t.host) && c < 2; ++c) {
      const auto &dev = b.rt.cards()[lane(c).b.card];
      auto elapsed = [&](const uint64_t *ts) { return 1000. * ((ts[1] - ts[0]) & dev.timestamp_mask) / dev.timer_hz; };
      const auto *ticks = lane(c).stage.ticks;
      const double staged = copying ? elapsed(ticks + 1) : 0;
      if (copying) t.stage_wait_ms = std::max(t.stage_wait_ms, elapsed(ticks));
      t.staged_gpu_ms = std::max(t.staged_gpu_ms, staged);
      t.gpu_ms = std::max(t.gpu_ms, (t.gpu ? elapsed(lane(c).ts) : 0) + staged);
    }
    note_routes(layer, n, true);
    if (routes) {
      auto &rows = routes->layers[layer];
      for (uint32_t j = 0; j < n * K; ++j) ++rows.prompt[ids[j]];
    }
    return t;
  }

  Lane &lane(uint32_t c) { return c ? *second : first; }

  Router::Batch batch(uint32_t n) const { return {n, counts, ntok}; }

  void record(auto fn) {
    if (pair) pair->begin();
    for (uint32_t c = 0; c < (pair ? 2u : 1u); ++c)
      fn(c, lane(c), pair ? pair->list(c) : *immediate);
    if (pair) pair->run();
    else immediate->synchronize();
  }

  // Paired decode has its own packets. A local verification tile needs the same
  // CPU misses and A8 resident products as its rows would get one at a time.
  bool prompt_tiles(uint32_t n, bool prompt) const {
    return prompt || n > (pair ? 1u : kRows);
  }

  Shortcut route(uint32_t layer, uint32_t n, std::span<const IO> io, const Routes *forced, bool prompt_rows,
                 bool norm_ready = false) {
    const bool prompt = prompt_tiles(n, prompt_rows);
    if (io.size() != (pair ? 2u : 1u)) throw std::invalid_argument("Nano MoE card count mismatch");
    prefetched.active = false;
    if (prefetched.copy_done.valid()) prefetched.copy_done.get();
    const auto start = Clock::now();
    const bool draft = layer == draft_layer;
    const auto prefix = layer_prefix(layer);
    auto entries = draft ? std::span(weights.draft_experts)
                         : weights.checkpoint_row(layer).row(std::span(weights.experts));
    if (entries.size() != N || !n || n > cap) throw std::invalid_argument("invalid MoE layer or rows");
    FFN::set_counts(n, counts, ffn_counts);
    *ntok = n;
    if (forced) std::copy_n(forced->ids, n * K, ids);
    record([&](uint32_t c, Lane &l, ze::List &list) {
      if (draft)
        l.router.hc.rms(list, n, io[c].pre, prefix + "shortcut_moe_pre_norm", l.read);
      else if (!norm_ready)
        l.router.hc.read(list, n, io[c].pre, prefix + "shortcut_moe_reader", prefix + "shortcut_moe_pre_norm",
                         nullptr, l.read);
      if (forced) {
        list.copy(l.gate.ids, ids, n * K * sizeof(int32_t));
        list.copy(l.gate.weights, forced->weights, n * K * sizeof(float));
      } else {
        l.router.gate(list, layer, batch(n), l.read, l.gate);
        if (!c) list.copy(ids, l.gate.ids, n * K * sizeof(int32_t));
      }
    });
    Shortcut work{layer, n, prompt_rows, entries};
    std::vector<MissJob> jobs;
    bool cpu_disk = false, stage_disk = false;
    const bool rare = prompt_rows && rare_on_cpu && n <= host_rows && !draft;
    std::array<uint32_t, N> frequency{};
    if (rare)
      for (uint32_t j = 0; j < n * K; ++j) ++frequency.at(uint32_t(ids[j]));
    for (const auto &e : entries)
      if (e.slot == 0) work.cache = {e.data, e.data1};
    for (uint32_t j = 0; j < n * K; ++j) {
      const auto id = uint32_t(ids[j]);
      if (id >= N) throw std::runtime_error("router ID out of range");
      const auto &e = entries[id];
      on_host[j] = (!prompt || (rare && frequency[id] <= rare_rows)) && e.tier != Tier::gpu;
      if (e.tier != Tier::gpu) {
        (on_host[j] ? jobs : work.staged).push_back({j / K, id, j % K});
        if (e.tier == Tier::disk) (on_host[j] ? cpu_disk : stage_disk) = true;
        ++(e.tier == Tier::host ? work.times.host : work.times.disk);
      } else {
        work.hits.push_back({j / K, id, e.slot, j % K});
        ++work.times.gpu;
      }
    }
    if (draft && (!jobs.empty() || !work.staged.empty())) throw std::runtime_error("nonresident Nano draft expert");
    if (!jobs.empty()) {
      misses.submit(entries, jobs, n);
      try {
        record([&](uint32_t c, Lane &l, ze::List &list) {
          l.router.project_input(list, layer, batch(n), l.read, l.down);
          if (!c) list.copy(input, l.down, n * D * sizeof(uint16_t));
        });
        work.cpu = misses.execute(input, host);
      } catch (...) {
        misses.cancel();
        throw;
      }
    }
    work.shared_reader = cpu_disk && stage_disk;
    work.times.wall_ms = ms(Clock::now() - start);
    return work;
  }

  MoeTimes complete(Shortcut &&work, std::span<const IO> io, bool norm_ready = false) {
    const auto start = Clock::now();
    const uint32_t layer = work.layer, n = work.rows;
    const bool prompt = prompt_tiles(n, work.prompt), draft = layer == draft_layer;
    auto &t = work.times;
    const auto prefix = layer_prefix(layer);
    std::optional<Staging> transfers;
    MissStats stats;
    const bool host_work = work.cpu.valid();
    if (!work.staged.empty()) {
      // CPU and GPU disk batches share one reader pool and its leases.
      if (work.shared_reader) stats = work.cpu.get();
      transfers.emplace(first.stage, weights.backing(), work.entries, work.staged, t, second ? &second->stage : nullptr);
    }
    auto finish = [&](uint32_t c, Lane &l, ze::List &list) {
      this->finish(layer, n, c, l, list, io[c], host, on_host);
    };
    // Submit the expert products and independent shared branch together. Decode needs
    // host results only when the reduction reads the missed ranks in host USM.
    const bool compact_prompt = pair && prompt;
    if (pair) pair->begin();
    else resident->reset_list();
    for (uint32_t c = 0; c < io.size(); ++c) {
      auto &l = lane(c);
      auto &list = pair ? pair->list(c) : *resident;
      if (!host_work)
        l.router.project_input(list, layer, batch(n), l.read, l.down);
      list.timestamp(l.ts);
      list.barrier();
      // Draft feedback amplifies A8 rounding before W1. Keep both products on the prompt FP16 tiles.
      l.gpu.record(list, work.cache[c], n, work.hits, l.down, l.products, !prompt && !draft);
      list.barrier();
      list.timestamp(l.ts + 1);
      if (draft)
        l.router.hc.rms(list, n, io[c].post, prefix + "ffn_norm", l.norm);
      else if (!norm_ready)
        l.router.hc.read(list, n, io[c].post, prefix + "ffn_connection.reader", prefix + "ffn_norm", l.read, l.norm);
      if (compact_prompt) {
        auto *out_pkt = l.prompt_packet(n);
        l.ffn.record_partial(list, layer + 1, true, n, counts, l.norm, l.scratch, out_pkt + size_t(n) * D);
      } else if (pair) {
        l.ffn.record_partial(list, layer + 1, true, n, counts, l.norm, l.scratch, l.products + n * K * D);
      } else {
        l.ffn.record(list, layer + 1, true, n, counts, l.norm, l.scratch, l.shared);
      }
      if (transfers) transfers->record(list, l.gpu, n, l.down, l.products, work.hits.size(), c);
      if (compact_prompt) {
        auto &hc = l.router.hc;
        auto *out_pkt = l.prompt_packet(n);
        list.launch(hc.lib.get(c, "router_bf16", "route_sum_local"),
                    {l.products, l.gate.weights, out_pkt}, n * D / 128, 1, 1, 128);
        pair->exchange(c, 0, lane(1 - c).remote, out_pkt, size_t(n) * (D + E) * sizeof(float));
        auto *p0 = c ? l.remote : out_pkt, *p1 = c ? out_pkt : l.remote;
        list.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16"), {p0, p1, io[c].sum}, n * D / 64, 1, 1, 64);
        list.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16"),
                    {p0 + size_t(n) * D, p1 + size_t(n) * D, l.shared}, n * E / 64, 1, 1, 64);
        l.router.finish(list, layer, batch(n), io[c].sum, l.latent, l.up);
        list.launch(hc.lib.get(c, "router_bf16", "route_add"), {l.shared, l.up, io[c].output},
                    n * E / 128, 1, 1, 128);
      } else if (pair) {
        pair->exchange(c, 0, lane(1 - c).remote, l.products, size_t(n) * (K * D + E) * sizeof(float));
        const auto offset = n * K * D;
        list.launch(l.router.hc.lib.get(c, "common_r8", "sum_pair_bf16"),
                    {(c ? l.remote : l.products) + offset, (c ? l.products : l.remote) + offset, l.shared},
                    n * E / 64, 1, 1, 64);
      }
      if (!compact_prompt && !host_work) finish(c, l, list);
    }
    if (!pair) resident->close();
    const auto &card = b.rt.cards()[b.card];
    const auto launch = Clock::now();
    if (transfers) {
      if (pair) {
        pair->close();
        transfers->run(pair->list(0), card, &pair->list(1), &pair->events());
      } else {
        transfers->run(*resident, card);
      }
    } else {
      if (pair) pair->run();
      else {
        resident->execute();
        resident->synchronize();
      }
    }
    const auto join = Clock::now();
    if (work.cpu.valid()) {
      const bool waiting = !work.cpu.ready();
      stats = work.cpu.get();
      if (waiting) t.join_ms = ms(Clock::now() - join);
    }
    if (!compact_prompt && host_work) record(finish);
    t.wall_ms += ms(Clock::now() - start);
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
    if (!transfers) measure_misses(t, stats, launch, join);
    else {
      t.cpu_ms += 1000 * stats.cpu_seconds;
      t.read_ms += 1000 * stats.disk_seconds;
      t.wait_ms += 1000 * stats.disk_wait_seconds;
      t.disk_bytes += stats.disk_bytes;
    }
    if (!draft) note_routes(layer, n, work.prompt);
    if (routes) {
      auto &rows = routes->layers[layer];
      auto &selected = work.prompt ? rows.prompt : rows.decode;
      for (uint32_t j = 0; j < n * K; ++j) ++selected[ids[j]];
    }
    return t;
  }

  MoeTimes run(uint32_t layer, uint32_t n, std::span<const IO> io, const Routes *forced, bool prompt) {
    if (prefetched.active && !forced && prompt && pair && prefetched.layer == layer && prefetched.n == n &&
        io.size() == 2)
      return run_prefetched(layer, n, io);
    return complete(route(layer, n, io, forced, prompt), io);
  }
};

void Moe::check_banks(const shared::BankLayout &banks, uint32_t prompt_rows) {
  using Packet = Impl::Packet;
  constexpr kernel_layout::RouteCapacity capacity{
      N, K, kRows, std::extent_v<decltype(Packet::ids)> / kRows, std::extent_v<decltype(Packet::input)> / kRows,
      0, ExpertOutput::rank_scatter};
  static_assert(std::extent_v<decltype(Packet::output)> == kRows * K * D);
  const auto product = ExpertProduct::relu2(D, Experts::hidden, ExpertOutput::rank_scatter);
  for (const auto &bank : banks.target()) capacity.check(bank, product, prompt_rows);
  for (const auto &bank : banks.draft()) capacity.check(bank, product, 0);
}

Moe::Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads, bool rare_on_cpu) {
  if (!capacity || capacity > max_capacity || !threads) throw std::invalid_argument("invalid MoE capacity or threads");
  impl_ = std::make_unique<Impl>(rt, router, weights, capacity, threads, rare_on_cpu);
}
void Moe::peer_buffers(PeerBuffers &buffers) {
  impl_->pair->begin();
  for (uint32_t c = 0; c < 2; ++c) {
    auto &lane = impl_->lane(c);
    buffers.add(c, lane.remote, &lane.b.ptrs);
  }
}

Moe::~Moe() {
  if (impl_) impl_->movement.drain();
}

void Moe::record(Pair &chain, uint32_t round, uint32_t index, uint32_t layer, IO first, IO second,
                 const Routes *forced, bool timed, uint32_t rows,
                 bool shortcut_norm_ready, bool ffn_norm_ready) {
  auto &m = *impl_;
  auto &plan = m.plan.at(index);
  if (!m.packets || plan.entries.front().layer != layer || round >= rounds || !rows || rows > kRows)
    throw std::invalid_argument("invalid Nano decode placement or exchange");
  auto &p = m.packets[index];
  plan.timed = timed;
  if (forced) {
    std::copy_n(forced->ids, rows * K, p.forced_ids);
    std::copy_n(forced->weights, rows * K, p.forced_weights);
  }
  chain.decode_rows(m.counts, rows);
  const auto prefix = "layers." + std::to_string(layer) + ".";
  p.request = p.answer = p.stuck[0] = p.stuck[1] = 0;
  if (m.miss_events) chain.split_layer(index);
  else chain.await_answer(p.answer);
  for (unsigned c = 0; c < 2; ++c) {
    auto &l = c ? *m.second : m.first;
    auto &peer = c ? m.first : *m.second;
    auto &q = chain.list(c);
    auto io = c ? second : first;
    auto &hc = l.router.hc;
    Router::Batch batch{rows, m.counts};
    auto mark = [&](unsigned i) {
      if (!timed) return;
      q.timestamp(p.ticks[c] + i);
      q.barrier();
    };
    mark(0);
    // The preceding mixer may already have written the shared FFN input to l.norm.
    auto *gate_in = l.read;
    if (!shortcut_norm_ready)
      hc.read(q, rows, io.pre, prefix + "shortcut_moe_reader", prefix + "shortcut_moe_pre_norm", nullptr, gate_in);
    if (forced) {
      q.copy(l.gate.ids, p.forced_ids, rows * K * sizeof(int32_t));
      q.copy(l.gate.weights, p.forced_weights, rows * K * sizeof(float));
    } else {
      l.router.gate(q, layer, batch, gate_in, l.gate);
    }
    if (!c) q.copy(p.ids, l.gate.ids, rows * K * sizeof(int32_t));
    l.router.project_input(q, layer, batch, gate_in, l.down);
    if (!c) q.copy(p.input, l.down, rows * D * sizeof(uint16_t));
    // On the event path rank zero signals router_ready after copying IDs and input to host memory (ADR-0142).
    if (m.miss_events && !c) q.signal((*m.miss_events)[model_ops::router_ready(index)]);
    // Gate logits die after top-k. Keep the per-rank mask there until route_sum.
    auto *mask = reinterpret_cast<uint8_t *>(l.gate.logits);
    mark(1);
    l.gpu.record_decode(q, plan.cache[c], rows, p.slots, l.gate.ids, l.down, l.products, mask,
                        c || m.miss_events ? nullptr : &p.request);
    mark(2);
    if (!ffn_norm_ready)
      hc.read(q, rows, io.post, prefix + "ffn_connection.reader", prefix + "ffn_norm", nullptr, l.norm);
    const auto offset = rows * K * D;
    l.ffn.record_partial(q, layer + 1, true, rows, m.counts, l.norm, l.scratch, l.products + offset);
    chain.exchange(c, round, peer.remote, l.products, rows * (K * D + E) * sizeof(float));
    q.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16_v4"),
             {(c ? l.remote : l.products) + offset, (c ? l.products : l.remote) + offset, l.shared},
             rows * E / 256, 1, 1, 64);
    mark(3);
    if (m.miss_events) q.wait({(*m.miss_events)[model_ops::miss_done(index)]});
    else q.launch(hc.lib.get(c, "moe_mxfp4", "moe_decode_join"), {mask, rows * K, &p.answer, &p.stuck[c]}, 1, 1, 1, 1);
    mark(4);
    m.finish(layer, rows, c, l, q, io, p.output, mask);
    mark(5);
  }
}

void Moe::record_draft(Pair &chain, uint32_t round, IO first, IO second, uint32_t rows) {
  auto &m = *impl_;
  if (!m.draft_slots || !m.draft_cache[0] || !m.draft_cache[1] || round >= rounds || !rows || rows > kRows)
    throw std::invalid_argument("invalid Nano draft MoE record");
  chain.decode_rows(m.counts, rows);
  const auto prefix = layer_prefix(draft_layer);
  for (unsigned c = 0; c < 2; ++c) {
    auto &l = c ? *m.second : m.first;
    auto &peer = c ? m.first : *m.second;
    auto &q = chain.list(c);
    auto io = c ? second : first;
    auto &hc = l.router.hc;
    Router::Batch batch{rows, m.counts};
    hc.rms(q, rows, io.pre, prefix + "shortcut_moe_pre_norm", l.read);
    l.router.gate(q, draft_layer, batch, l.read, l.gate);
    l.router.project_input(q, draft_layer, batch, l.read, l.down);
    auto *mask = reinterpret_cast<uint8_t *>(l.gate.logits);
    l.gpu.record_draft(q, m.draft_cache[c], rows, m.draft_slots, l.gate.ids, l.down, l.products, mask);
    hc.rms(q, rows, io.post, prefix + "ffn_norm", l.norm);
    const auto offset = rows * K * D;
    l.ffn.record_partial(q, draft_layer + 1, true, rows, m.counts, l.norm, l.scratch, l.products + offset);
    chain.exchange(c, round, peer.remote, l.products, rows * (K * D + E) * sizeof(float));
    q.launch(hc.lib.get(c, "common_r8", "sum_pair_bf16_v4"),
             {(c ? l.remote : l.products) + offset, (c ? l.products : l.remote) + offset, l.shared},
             rows * E / 256, 1, 1, 64);
    m.finish(draft_layer, rows, c, l, q, io, nullptr, mask);
  }
}

void Moe::prepare_draft(uint32_t rows) {
  if (!impl_->draft_slots || !rows || rows > kRows) throw std::invalid_argument("invalid Nano draft replay");
  *impl_->counts = rows;
}

void Moe::prepare_decode(uint32_t rows, bool timed) {
  auto &m = *impl_;
  if (!m.packets || !rows || rows > kRows) throw std::invalid_argument("invalid Nano decode replay");
  *m.counts = rows;
  for (uint32_t i = 0; i < layers; ++i) {
    auto &p = m.packets[i];
    p.request = p.answer = p.stuck[0] = p.stuck[1] = 0;
    m.plan[i].timed = timed;
  }
}

double Moe::service(Pair &chain) {
  auto &m = *impl_;
  double waiting = 0;
  auto service_layer = [&](uint32_t i) {
    auto &p = m.packets[i];
    auto &plan = m.plan[i];
    auto &t = plan.times;
    t = {};
    const auto start = Clock::now();
    const uint32_t rows = *m.counts;
    std::array<MissJob, kRows * K> jobs;
    uint32_t n = 0;
    for (uint32_t j = 0; j < rows * K; ++j) {
      const auto id = uint32_t(p.ids[j]);
      if (id >= N) throw std::runtime_error("router ID out of range");
      const auto &e = plan.entries[id];
      if (e.tier != Tier::gpu) {
        jobs[n++] = {j / K, id, j % K};
        ++(e.tier == Tier::host ? t.host : t.disk);
      } else {
        ++t.gpu;
      }
      if (m.routes) ++m.routes->layers[e.layer].decode[id];
    }
    if (m.use_) shared::note_routing_ids(*m.use_, m.weights.banks.range(i), p.ids, rows * K, 1.0f);
    if (n) {
      m.misses.submit(plan.entries, std::span(jobs).first(n), rows);
      const auto stats = m.misses.compute(p.input, p.output);
      if (!m.miss_events) cpu::publish_answer(p.answer, 1);
      // All work for this request lies inside the submitted chain, including its join wait.
      measure_misses(t, stats, start, Clock::now());
    }
  };
  if (m.miss_events) {
    chain.take_splits(layers);
    auto &events = *m.miss_events;
    for (uint32_t i = 0; i < events.size(); ++i) ZE_CHECK(zeEventHostReset(events[i]));
    bool computed = false;
    model_ops::run_event_decode(
        2, 0, layers,
        [&](uint32_t c) { chain.list(c).execute(); },
        [&](uint32_t c) { chain.list(c).synchronize(); },
        [] {}, [] {},  // Nano has no n-gram gather.
        [&](uint32_t i) {
          const auto start = Clock::now();
          events.synchronize(model_ops::router_ready(i));
          waiting += ms(Clock::now() - start);
        },
        [&](uint32_t i) {
          service_layer(i);
          computed = true;
        },
        [&](uint32_t i) {
          if (!computed) std::fill_n(m.packets[i].output, kRows * K * D, 0.f);
          computed = false;
          ZE_CHECK(zeEventHostSignal(events[model_ops::miss_done(i)]));
        },
        ze::queue_stuck, ze::mark_stuck);
    return waiting;
  }
  uint32_t i = 0;
  try {
    for (; i < layers; ++i) {
      const auto start = Clock::now();
      cpu::await_request(m.packets[i].request, 1, m.plan[i].entries.front().layer);
      waiting += ms(Clock::now() - start);
      service_layer(i);
    }
  } catch (...) {
    // A read or routing error must not strand either queue waiting for an answer.
    for (; i < layers; ++i) {
      auto &p = m.packets[i];
      std::fill_n(p.output, kRows * K * D, 0.f);
      cpu::publish_answer(p.answer, 1);
    }
    chain.wait();
    throw;
  }
  return waiting;
}

MoeTimes Moe::result(uint32_t index) const {
  auto &m = *impl_;
  auto t = m.plan.at(index).times;
  t.gpu_bytes = t.gpu * Experts::slot_bytes;
  t.host_bytes = t.host * Experts::slot_bytes;
  for (unsigned c = 0; c < 2; ++c) {
    if (m.packets[index].stuck[c]) throw std::runtime_error("Nano timed out waiting for CPU experts");
    if (!m.plan[index].timed) continue;
    const auto &dev = m.b.rt.cards()[c];
    auto *ts = m.packets[index].ticks[c];
    auto ticks = [&](unsigned i, unsigned j) { return (ts[j] - ts[i]) & dev.timestamp_mask; };
    const double scale = 1000. / dev.timer_hz;
    const double expert = t.gpu ? ticks(1, 2) * scale : 0;
    t.gpu_ms = std::max(t.gpu_ms, expert);
    t.join_ms = std::max(t.join_ms, ticks(3, 4) * scale);
    t.wall_ms = std::max(t.wall_ms, ticks(0, 5) * scale);
    if (auto *profile = PairProfile::active) {
      auto &lane = profile->lanes[c];
      lane.expert_ms += expert;
      lane.routed += ticks(0, 5);
      lane.other -= ticks(0, 5);
      lane.join_ms += ticks(3, 4) * scale;
    }
  }
  return t;
}

Moe::Products Moe::products() const {
  auto &l = impl_->first;
  return {l.read, l.norm, l.down, l.shared, l.latent, l.up};
}

Router::Selection Moe::selected(uint32_t card) const {
  if (card == 0) return impl_->first.gate;
  if (card == 1 && impl_->second) return impl_->second->gate;
  throw std::invalid_argument("invalid Nano router card");
}

Moe::Shortcut Moe::route(uint32_t layer, uint32_t rows, const uint16_t *pre, const Routes *forced, bool prompt,
                         bool norm_ready) {
  const IO io[] = {{pre, nullptr, nullptr, nullptr}};
  return impl_->route(layer, rows, io, forced, prompt, norm_ready);
}

MoeTimes Moe::complete(Shortcut work, const uint16_t *post, uint16_t *sum, uint16_t *output, bool norm_ready) {
  const IO io[] = {{nullptr, post, sum, output}};
  return impl_->complete(std::move(work), io, norm_ready);
}

MoeTimes Moe::run(uint32_t layer, uint32_t n, const uint16_t *pre, const uint16_t *post,
                  uint16_t *sum, uint16_t *output, const Routes *forced, bool prompt) {
  const IO io[] = {{pre, post, sum, output}};
  return impl_->run(layer, n, io, forced, prompt);
}
MoeTimes Moe::run_pair(uint32_t layer, uint32_t n, const uint16_t *pre0, const uint16_t *pre1,
                       const uint16_t *post0, const uint16_t *post1, uint16_t *sum0, uint16_t *sum1,
                       uint16_t *output0, uint16_t *output1, const Routes *forced, bool prompt) {
  const IO io[] = {{pre0, post0, sum0, output0}, {pre1, post1, sum1, output1}};
  return impl_->run(layer, n, io, forced, prompt);
}

bool Moe::can_prefetch() const { return impl_->full_stage_slots > 0; }

uint16_t *Moe::norm_buf(uint32_t card) const {
  return (card && impl_->second) ? impl_->second->norm : impl_->first.norm;
}

uint16_t *Moe::shortcut_norm_buf(uint32_t card) const {
  return (card && impl_->second) ? impl_->second->read : impl_->first.read;
}

void Moe::prefetch_gate(ze::List &list, uint32_t card, uint32_t layer, uint32_t rows, const uint16_t *pre,
                        bool norm_ready) {
  impl_->prefetch_gate(list, card, layer, rows, pre, norm_ready);
}

void Moe::prefetch_stage(uint32_t layer, uint32_t rows) {
  impl_->prefetch_stage(layer, rows);
}


void Moe::enable_routing(std::vector<float> *use, std::vector<float> *prompt_use, std::vector<uint32_t> *profile) {
  auto &m = *impl_;
  const auto size = m.weights.banks.experts();
  if ((use && use->size() != size) || (prompt_use && prompt_use->size() != size) ||
      (profile && profile->size() != size))
    throw std::invalid_argument("Nano routing counters do not match the target banks");
  m.selectable = false;
  m.use_ = use;
  m.prompt_use_ = prompt_use;
  m.profile_ = profile;
  if (!use || m.weights.banks.size() != layers || m.weights.experts.size() != size) return;
  for (uint32_t i = 0; i < layers; ++i) {
    if (!m.weights.owns(i)) continue;
    bool host = false, disk = false, gpu = m.weights.vm_backed();
    for (const auto &e : m.weights.row(i)) {
      host |= e.tier == Tier::host;
      disk |= e.tier == Tier::disk;
      gpu |= e.tier == Tier::gpu;
    }
    if ((host && gpu) || (disk && (gpu || host))) {
      m.selectable = true;
      break;
    }
  }
}

void Moe::prepare_swaps(uint32_t limit) {
  auto &m = *impl_;
  if (m.movement.has_swap()) throw std::logic_error("unfinished Nano swap round");
  if (!m.use_ || !m.selectable || !limit) return;
  m.copy_lists();
  limit = std::min(limit, 32u);
  auto &stage = m.scratch(limit);
  m.movement.start_swap(shared::SwapKind::exchange, [&m, &stage, limit, use = *m.use_] {
    const auto tables = m.weights.swap_tables();
    auto choices = shared::choose_swaps(m.weights.banks, use, tables.state, limit, {}, {}, tables.tiers);
    if (choices.empty()) return;
    m.read_slots([&](auto download) {
      for (size_t j = 0; j < choices.size(); ++j) {
        const auto &w = choices[j];
        auto layer = m.weights.row(w.layer);
        if (w.from == Tier::disk)
          m.weights.promote(layer[w.in], stage[j]);
        else
          download(layer[w.out], stage[j]);
      }
    });
    m.choices = std::move(choices);
  });
}

void Moe::require_valid() const { impl_->movement.require_valid(); }

void Moe::check_swaps(shared::SwapGate &gate, bool kv_short) const {
  gate.include(impl_->movement, kv_short);
}

bool Moe::swaps_ready() const { return impl_->movement.ready(); }

bool Moe::swaps_settled() const {
  return impl_->movement.succeeded() && impl_->choices.empty() && impl_->refills.empty() && impl_->evictions.empty();
}

uint32_t Moe::finish_swaps(uint32_t limit) {
  auto &m = *impl_;
  m.movement.join_swap();
  m.settle_moves();
  if (!m.refills.empty()) {
    auto refills = std::exchange(m.refills, {});
    limit = std::min(limit, uint32_t(refills.size()));
    for (const auto &r : std::span(refills).first(limit)) {
      auto &e = *r.entry;
      m.borrowed[r.layer].push_back(e.data);
      e.tier = Tier::gpu;
      e.slot = r.slot;
      e.data = r.first;
      e.data1 = r.second;
      if (m.packets) m.packets[r.layer].slots[e.id] = e.slot;
    }
    return limit;
  }
  auto choices = std::exchange(m.choices, {});
  limit = std::min(limit, uint32_t(choices.size()));
  if (!limit) return 0;
  const uint32_t cards = m.second ? 2 : 1;
  const size_t bytes = m.weights.parts.bytes(0);
  auto &stage = m.swap_stage[m.bank];
  auto copy = [&](uint32_t c) -> ze::List & { return *m.swap_copy[c]; };
  m.moves.reserve(limit);
  auto submit = [&] {
    for (size_t j = 0; j < limit; ++j) {
      const auto &w = choices[j];
      if (w.to != Tier::gpu) continue;
      const auto &in = m.weights.row(w.layer)[w.in];
      const auto &out = m.weights.row(w.layer)[w.out];
      const auto *src = w.from == Tier::disk ? stage[j] : in.data;
      copy(0).copy(out.data, src, bytes);
      if (cards == 2) copy(1).copy(out.data1, src + bytes, m.weights.parts.bytes(1));
    }
  };
  m.movement.publish(cards, submit, [&](size_t c) { m.wait_copy(c); }, [&] {
    for (size_t j = 0; j < limit; ++j) {
      const auto &w = choices[j];
      auto &in = m.weights.row(w.layer)[w.in];
      auto &out = m.weights.row(w.layer)[w.out];
      std::swap(in.tier, out.tier);
      std::swap(in.slot, out.slot);
      std::swap(in.data, out.data);
      std::swap(in.data1, out.data1);
      if (w.from == Tier::host || w.to == Tier::host) {
        auto &host = w.to == Tier::host ? in : out;
        m.moves.push_back({&host, host.data});
        host.data = stage[j];
      }
      if (m.packets) {
        m.packets[w.layer].slots[in.id] = in.slot;
        m.packets[w.layer].slots[out.id] = out.slot;
      }
    }
    m.bank ^= 1;
  });
  if (!m.moves.empty())
    m.movement.start_move([&m] {
      for (auto [entry, dest] : m.moves) std::memcpy(dest, entry->data, Experts::slot_bytes);
    });
  return limit;
}

void Moe::prepare_refills(std::span<const shared::RefillChoice> choices) {
  auto &m = *impl_;
  if (m.movement.has_swap() || !m.refills.empty()) throw std::logic_error("unfinished Nano refill");
  if (choices.empty()) return;
  m.settle_moves();
  m.copy_lists();
  const uint32_t cards = m.second ? 2 : 1;
  const size_t bytes = m.weights.parts.bytes(0);
  std::vector<Impl::Refill> refills;
  refills.reserve(choices.size());
  std::array<std::bitset<N>, layers> slots{}, seen{};
  std::array<uint32_t, layers> count{};
  size_t disk = 0;
  for (const auto &[layer, id, slot] : choices) {
    if (layer >= layers || !m.weights.owns(layer) || id >= N || uint32_t(slot) >= N)
      throw std::invalid_argument("invalid Nano refill indices");
    if (!count[layer]++)
      for (const auto &live : m.weights.row(layer))
        if (live.tier == Tier::gpu) slots[layer].set(live.slot);
    if (slots[layer][slot] || seen[layer][id]) throw std::invalid_argument("occupied Nano refill");
    slots[layer].set(slot);
    seen[layer].set(id);
    auto &e = m.weights.row(layer)[id];
    if (e.tier == Tier::gpu || (e.tier == Tier::host) != bool(e.data))
      throw std::invalid_argument("invalid Nano refill tier");
    auto dst = [&](uint32_t c) { return m.weights.vm_cache_regions(c).at(layer).va + size_t(slot) * m.weights.parts.bytes(c); };
    refills.push_back({&e, layer, uint32_t(slot), dst(0), m.second ? dst(1) : nullptr});
    disk += e.tier == Tier::disk;
  }
  for (uint32_t l = 0; l < layers; ++l)
    if (count[l]) m.borrowed[l].reserve(m.borrowed[l].size() + count[l]);
  auto &stage = m.scratch(std::min<size_t>(disk, 2));
  m.movement.start_swap(shared::SwapKind::refill, [&m, &stage, cards, bytes, batch = std::move(refills)]() mutable {
    size_t i = 0;
    while (i < batch.size()) {
      // Empty slots have no readers. A disk source is reusable only after both uploads.
      shared::ExpertMovement::transfer(cards, [&] {
        size_t next = 0;
        for (; i < batch.size(); ++i) {
          const auto &r = batch[i];
          auto *src = r.entry->data;
          if (!src) {
            if (next == stage.size()) break;
            src = stage[next++];
            m.weights.promote(*r.entry, src);
          }
          m.swap_copy[0]->copy(r.first, src, bytes);
          if (r.second) m.swap_copy[1]->copy(r.second, src + bytes, m.weights.parts.bytes(1));
        }
      }, [&](size_t c) { m.wait_copy(c); });
    }
    m.refills = std::move(batch);
  });
}

void Moe::prepare_evictions(std::span<const shared::LayerEvict> plan) {
  auto &m = *impl_;
  if (m.movement.has_swap() || !m.evictions.empty()) throw std::logic_error("unfinished Nano eviction");
  std::vector<Impl::Victim> victims;
  std::bitset<layers> seen;
  for (const auto &ev : plan) {
    if (ev.layer >= layers || seen[ev.layer]) throw std::logic_error("invalid Nano eviction layer");
    seen.set(ev.layer);
    std::bitset<N> ids;
    const auto &spare = m.borrowed[ev.layer];
    size_t left = spare.size();
    for (uint32_t id : ev.victims) {
      if (!left || id >= N || ids[id] || m.weights.row(ev.layer)[id].tier != Tier::gpu)
        throw std::logic_error("invalid Nano eviction plan");
      ids.set(id);
      victims.push_back({ev.layer, id, spare[--left]});
    }
  }
  if (victims.empty()) return;
  m.copy_lists();
  m.movement.start_swap(shared::SwapKind::eviction, [&m, batch = std::move(victims)]() mutable {
    m.read_slots([&](auto download) {
      for (const auto &v : batch)
        if (v.dest) download(m.weights.row(v.layer)[v.id], v.dest);
    });
    m.evictions = std::move(batch);
  });
}

void Moe::finish_evictions() {
  auto &m = *impl_;
  m.movement.join_swap();
  for (const auto &v : m.evictions) {
    auto &e = m.weights.row(v.layer)[v.id];
    m.borrowed[v.layer].pop_back();
    e.tier = v.dest ? Tier::host : Tier::disk;
    e.slot = UINT32_MAX;
    e.data = v.dest;
    e.data1 = nullptr;
    if (m.packets) m.packets[v.layer].slots[v.id] = UINT32_MAX;
  }
  m.evictions.clear();
}

void Moe::move_expert_slot(uint32_t layer_idx, uint32_t from_slot, uint32_t to_slot) {
  auto &m = *impl_;
  if (layer_idx >= layers || from_slot >= N || to_slot >= N)
    throw std::invalid_argument("invalid Nano slot move indices");
  if (from_slot == to_slot) return;
  ResidentExpert *mover = nullptr;
  for (auto &e : m.weights.row(layer_idx)) {
    if (e.tier == Tier::gpu && e.slot == from_slot) {
      mover = &e;
      break;
    }
  }
  if (!mover) throw std::runtime_error("Nano move_expert_slot: source slot empty");
  const bool dual = m.second.has_value();
  const size_t part = m.weights.parts.bytes(0);
  auto r0 = m.weights.vm_cache_regions(0).at(layer_idx);
  uint8_t *dst0 = r0.va + size_t(to_slot) * part;
  uint8_t *dst1 = nullptr;
  if (dual) dst1 = m.weights.vm_cache_regions(1).at(layer_idx).va + size_t(to_slot) * m.weights.parts.bytes(1);
  auto copy = [&](size_t c) -> ze::List & { return c ? m.second->stage.copy : m.first.stage.copy; };
  m.movement.publish(dual ? 2 : 1, [&] {
    copy(0).copy(dst0, mover->data, part);
    if (dual) copy(1).copy(dst1, mover->data1, m.weights.parts.bytes(1));
  }, [&](size_t c) { shared::wait_expert_copy(copy(c)); }, [&] {
    mover->slot = to_slot;
    mover->data = dst0;
    mover->data1 = dst1;
    if (m.packets) m.packets[layer_idx].slots[mover->id] = to_slot;
  });
}

}  // namespace engine::nemochonk
