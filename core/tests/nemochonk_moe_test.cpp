// Record Nano MoE lists against a CPU allocation tracker. No kernel executes. Skips (77) on a CPU without the
// features of the tests' ggml build, which computes the misses.
#include <set>
#include <sys/mman.h>
#include <unistd.h>

#include "cpu/features.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/ffn.h"
#include "models/nemochonk/moe.h"
#include "models/nemochonk/pair.h"
#include "models/nemochonk/staging.h"
#include "moe_tile.h"
#include "test_util.h"

namespace {
using namespace engine;
using namespace engine::nemochonk;

std::map<uintptr_t, size_t> regions;
std::string kernel;
unsigned groups;
const uint8_t *decode_cache[2]{};
bool stuck, probe_timeout, fail_free, lose_stage;
void *stage;
bool reject_recording, fail_upload;
int fail_copy_rank = -1;
const ResidentExpert *check_before_wait;
unsigned gates, stamps, peer_products, vector_sums, stage_events;
struct Recording {
  std::vector<uint32_t *> requests;
  std::vector<ze_event_handle_t> waits;
};
std::map<const ze::List *, Recording> recordings;
unsigned poll_mask = 3, joins, signals;
std::map<ze_event_handle_t, bool> answers;
std::set<ze_event_handle_t> ready_events;
std::vector<ze_event_handle_t> ready_signals;
unsigned executed[2], drained[2];
std::vector<const uint16_t *> norm_writes[2], projection_inputs[2];

template <class F>
void invalid(F f, const char *what) {
  try {
    f();
    EXPECT(false, "accepted %s", what);
  } catch (const std::invalid_argument &) {
  }
}

// Alias all expert planes in a sparse shard. Only the trunk is loaded at open.
Residency weights(ze::Runtime &rt, bool share = false) {
  char path[] = "moe-test.XXXXXX";
  const int fd = mkstemp(path);
  EXPECT(fd >= 0 && !ftruncate(fd, Experts::slot_bytes), "create shard");
  close(fd);
  struct File {
    const char *path;
    ~File() { unlink(path); }
  } file{path};
  Weights w{{path}, {}};
  std::vector<LayerPlan> plan;
  std::vector<SplitTensor> split;
  w.tensors["norm"] = {QT_BF16, {1}, {0, 0, 2}, {}, {}};
  split.push_back({"norm", 1, 2, 2});
  for (unsigned l = 0; l < Moe::layers; ++l) {
    plan.push_back({l, 0, 0, Router::experts});
    for (unsigned id = 0; id < Router::experts; ++id) {
      const auto base = layer_prefix(l) + "experts." + std::to_string(id);
      const auto a = base + ".w1.weight", b = base + ".w2.weight";
      const DiskSpan codes{0, 0, 1572864}, scales{0, 1572864, 98304};
      w.tensors[a] = {QT_MXFP4, {4096, 768}, codes, scales, {}, SplitAxis::rows};
      w.tensors[b] = {QT_MXFP4, {768, 4096}, codes, scales, {}, SplitAxis::columns};
      split.push_back({a, 1, 786432, 786432});
      split.push_back({a + "_scale", 1, 49152, 49152});
      split.push_back({b, 768, 1024, 2048});
      split.push_back({b + "_scale", 768, 64, 128});
    }
  }
  if (rt.ncards() == 1) split.clear();
  return Residency(rt, w, plan, split, false, share);
}

void borrowed_slots(ze::Runtime &rt, Router router, Residency &w) {
  Moe moe(rt, router, w, 1, 1);
  constexpr size_t half = Experts::slot_bytes / 2;
  const auto saved = w.experts[1];
  std::vector<uint8_t> host(2 * half, 0x51);
  host.back() = 0x18;
  w.experts[1].data = host.data();
  w.experts[1].tier = Tier::host;
  const shared::RefillChoice batch[] = {{0, 0, 0}, {0, 1, 1}, {0, 2, 2}, {0, 3, 3}};
  const auto check_old = [&] {
    EXPECT(w.experts[1].tier == Tier::host && w.experts[1].data == host.data(), "lost host position");
    for (unsigned id : {0, 2, 3})
      EXPECT(w.experts[id].tier == Tier::disk && !w.experts[id].data, "lost disk position");
  };
  const shared::RefillChoice duplicate[] = {{0, 0, 0}, {0, 2, 0}};
  invalid([&] { moe.prepare_refills(duplicate); }, "duplicate slot");
  fail_upload = true;
  moe.prepare_refills(batch);
  try {
    moe.finish_swaps(4);
    EXPECT(false, "ignored failed VM refill");
  } catch (const std::runtime_error &) {
  }
  EXPECT(!moe.finish_swaps(4), "published failed VM refill");
  check_old();
  moe.prepare_refills(batch);
  EXPECT(!moe.finish_swaps(0), "published canceled VM refill");
  check_old();
  moe.prepare_refills(batch);
  EXPECT(!moe.swaps_settled(), "reported unpublished VM refill as settled");
  check_old();
  EXPECT(moe.finish_swaps(4) == 4 && moe.swaps_settled(), "missing refills");
  auto &e = w.experts[1];
  EXPECT(e.data[0] == 0x51 && e.data1[half - 1] == 0x18, "wrong rank offset");
  std::fill(host.begin(), host.end(), 0);
  const shared::LayerEvict evict{0, 0, {3, 2, 1, 0}, {}};
  const shared::LayerEvict bad{0, 0, {3, 3}, {}};
  try {
    moe.prepare_evictions({&bad, 1});
    EXPECT(false, "duplicate victim");
  } catch (const std::logic_error &) {
  }
  fail_copy_rank = 1;
  moe.prepare_evictions({&evict, 1});
  try {
    moe.finish_evictions();
    EXPECT(false, "ignored failed victim download");
  } catch (const std::runtime_error &) {
  }
  moe.finish_evictions();
  EXPECT(moe.swaps_settled(), "failed eviction pending");
  moe.prepare_evictions({&evict, 1});
  for (uint32_t i = 0; i < 4; ++i)
    EXPECT(w.experts[i].tier == Tier::gpu && w.experts[i].slot == i, "early eviction");
  moe.finish_evictions();
  check_old();
  EXPECT(host[0] == 0x51 && host.back() == 0x18, "host expert not restored");
  w.experts[1] = saved;
}

void exchanges(ze::Runtime &rt, Router router, Residency &w) {
  std::vector<float> use(w.banks.experts());
  std::vector<uint8_t> host(Experts::slot_bytes, 0x36);
  const std::vector<ResidentExpert> saved(w.experts.begin(), w.experts.begin() + 4);
  Moe moe(rt, router, w, 1, 1);
  auto row = w.row(0);
  row[1].tier = Tier::host;
  row[1].data = host.data();
  const shared::RefillChoice seed{0, 0, 0};
  moe.prepare_refills({&seed, 1});
  EXPECT(moe.finish_swaps(1) == 1, "seed slot");
  const shared::RefillChoice occupied{0, 3, 0};
  invalid([&] { moe.prepare_refills({&occupied, 1}); }, "live slot");
  moe.enable_routing(&use, nullptr);
  use[2] = 10;
  moe.prepare_swaps(1);
  EXPECT(moe.finish_swaps(0) == 0 && row[0].tier == Tier::gpu, "canceled promotion");
  check_before_wait = &row[0];
  moe.prepare_swaps(1);
  EXPECT(moe.finish_swaps(1) == 1 && row[2].tier == Tier::gpu && row[0].tier == Tier::disk, "disk to GPU");
  check_before_wait = &row[2];
  use[1] = 100;
  moe.prepare_swaps(1);
  EXPECT(moe.finish_swaps(1) == 1 && row[1].tier == Tier::gpu && row[2].tier == Tier::host &&
             row[1].data[0] == 0x36 && row[1].data1[0] == 0x36, "RAM to GPU");
  check_before_wait = &row[1];
  use[3] = 50;
  moe.prepare_swaps(1);
  EXPECT(moe.finish_swaps(1) == 1 && row[3].tier == Tier::host && row[2].tier == Tier::disk, "disk to RAM");
  moe.finish_swaps(0);
  EXPECT(row[3].data == host.data() && host[0] == 0, "retire promotion buffer");
  use[2] = 500;
  fail_copy_rank = 1;
  moe.prepare_swaps(1);
  try {
    moe.finish_swaps(1);
    EXPECT(false, "ignored split upload failure");
  } catch (const std::runtime_error &) {
  }
  check_before_wait = nullptr;
  EXPECT(row[1].tier == Tier::gpu && row[2].tier == Tier::disk, "published partial upload");
  try {
    moe.require_valid();
    EXPECT(false, "read half overwritten slot");
  } catch (const std::runtime_error &) {
  }
  std::copy(saved.begin(), saved.end(), row.begin());
}

void capacity(ze::Runtime &rt, Router router, Residency &w) {
  auto &lib = router.hc.lib;
  Pair pair(rt, lib, Moe::rounds);
  invalid([&] { Moe oversized(rt, router, w, 131072 + 64, 1); }, "oversized prompt chunk");
  Moe moe(rt, router, w, 1, 1);
  pair.begin();
  moe.record(pair, 0, 0, 0, {}, {}, nullptr, false, 8);
  EXPECT(groups == 2, "missing decode on one or both cards");
  if (w.vm_backed())
    for (unsigned c : {0, 1})
      EXPECT(decode_cache[c] == w.vm_cache_regions(c)[0].va, "missing cache for a later refill on card %u", c);
  pair.close();
  moe.prepare_decode(1, false);
  invalid([&] { pair.replay_submit(); }, "replay with another list's row count");
  for (auto n : {0u, 9u, UINT32_MAX}) {
    invalid([&] { moe.prepare_decode(n, false); }, "decode replay rows");
    invalid([&] { moe.prepare_draft(n); }, "draft replay rows");
  }
  Experts one(rt, lib, 0, 1);
  for (auto n : {0u, 2u, 0x80000001u})
    invalid([&] { one.record_decode(pair.list(0), nullptr, n, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); },
            "oversized decode");
  invalid([&] { one.record_decode(pair.list(1), nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); },
          "wrong decode card");
}

void decode_norms(ze::Runtime &rt, Router router, Residency &w) {
  Pair pair(rt, router.hc.lib, Moe::rounds);
  Moe moe(rt, router, w, 1, 1);
  for (bool shortcut_ready : {false, true}) {
    for (bool ffn_ready : {true, false}) {
      pair.begin();
      for (unsigned c : {0, 1}) {
        norm_writes[c].clear();
        projection_inputs[c].clear();
      }
      moe.record(pair, 0, 0, 0, {}, {}, nullptr, false, 1, shortcut_ready, ffn_ready);
      pair.close();
      for (unsigned c : {0, 1}) {
        const auto *shortcut = moe.shortcut_norm_buf(c), *ffn = moe.norm_buf(c);
        std::vector<const uint16_t *> expected;
        if (!shortcut_ready) expected.push_back(shortcut);
        if (!ffn_ready) expected.push_back(ffn);
        EXPECT(shortcut != ffn && norm_writes[c] == expected,
               "card %u: wrong norm destination (shortcut ready %d, FFN ready %d)", c, shortcut_ready, ffn_ready);
        // Gate and down projection take the shortcut; shared W1 takes the post-mixer input.
        const auto &in = projection_inputs[c];
        EXPECT(in.size() >= 3 && in[0] == shortcut && in[1] == shortcut && in[2] == ffn,
               "card %u: wrong decode projection input", c);
      }
    }
  }
}

void single_shortcut(ze::Runtime &rt, Router router, Residency &w) {
  Moe moe(rt, router, w, 1, 1);
  const auto *pre = moe.shortcut_norm_buf(0), *post = moe.norm_buf(0);
  EXPECT(pre != post, "post-mixer norm aliases its shortcut");
  EXPECT(regions.at(uintptr_t(moe.ffn_hidden(0))) == size_t(FFN::tile) * w.dense_width * sizeof(uint16_t),
         "wrong single-rank FFN scratch size");
  const int32_t ids[Router::used]{};
  const float scores[Router::used]{};
  const Routes forced{ids, scores};
  // Abandon a shortcut as on a mixer error. The next route needs the same disk reader and scratch.
  { auto pending = moe.route(0, 1, nullptr, &forced, false); }
  for (bool resident : {false, true}) {
    if (resident) {
      auto &e = w.experts[0];
      e.tier = Tier::gpu;
      e.slot = 0;
      e.data = w.trunk.at("norm");
    }
    for (bool ready : {false, true}) {
      norm_writes[0].clear();
      projection_inputs[0].clear();
      const auto before = drained[0];
      auto pending = moe.route(0, 1, nullptr, nullptr, false, ready);
      const auto &in = projection_inputs[0];
      EXPECT(in.size() == 2 && in.front() == pre && drained[0] == before + 1, "gate and down must share a submission");
      const auto t = moe.complete(std::move(pending), nullptr, nullptr, nullptr, ready);
      EXPECT(t.gpu == (resident ? Router::used : 0) && t.gpu + t.disk == Router::used, "incorrect route counts");
      const auto expected = ready ? std::vector<const uint16_t *>{} : std::vector{pre, post};
      EXPECT(norm_writes[0] == expected, "incorrect normalization writes");
      EXPECT(in.size() >= 3 && in[1] == pre && in[2] == post, "projection used the wrong residual");
    }
  }
}

void projection_failure(ze::Runtime &rt, Router router, Residency &w) {
  Moe moe(rt, router, w, 1, 1);
  int32_t ids[Router::used];
  float scores[Router::used]{};
  for (unsigned i = 0; i < Router::used; ++i) ids[i] = i;
  const Routes routes{ids, scores};
  auto decode = [&] {
    return moe.run_pair(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &routes);
  };
  auto projection = w.trunk1.extract("layers.0.routed_expert_down_proj.weight");
  const auto before = w.reader().bytes_read();
  try {
    decode();
    EXPECT(false, "recorded missing projection");
  } catch (const std::out_of_range &) {
  }
  w.trunk1.insert(std::move(projection));
  const auto read = w.reader().bytes_read() - before;
  try {
    EXPECT(decode().disk == Router::used, "retry lost disk assignments");
  } catch (const std::exception &e) {
    EXPECT(false, "retry after projection error: %s", e.what());
  }
  EXPECT(read == Router::used * Experts::slot_bytes, "outstanding reads at projection failure");
}

void prefetch_cards(ze::Runtime &rt, Router router, Residency &w) {
  for (auto &e : w.experts) {
    e.tier = e.id == Router::experts - 1 ? Tier::host : Tier::gpu;
    e.slot = e.tier == Tier::gpu ? e.id : UINT32_MAX;
    e.data = e.data1 = w.trunk.at("norm");
  }
  stage_events = 2 * StageBuffers::batches(w.backing().capacity());
  Moe moe(rt, router, w, 1, 1);
  stage_events = 0;
  EXPECT(moe.can_prefetch(), "expected whole-layer prefetch");
  for (uint32_t c : {0, 1})
    EXPECT(regions.at(uintptr_t(moe.ffn_hidden(c))) == size_t(FFN::tile) * w.dense_width,
           "wrong split FFN scratch size");
  std::vector<float> counts(Moe::layers * Router::experts);
  std::vector<uint32_t> profile(counts.size() - 1);
  invalid([&] { moe.enable_routing(nullptr, &counts, &profile); }, "truncated routing profile");
  profile.resize(counts.size());
  moe.enable_routing(nullptr, &counts, &profile);
  Pair pair(rt, router.hc.lib, 1);
  pair.begin();
  for (unsigned c : {0, 1}) moe.prefetch_gate(pair.list(c), c, 0, 1, nullptr);
  pair.run();
  moe.prefetch_stage(0, 1);
  const auto recorded = gates;
  reject_recording = true;
  invalid([&] { moe.run(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, true); }, "single-card prefetched run");
  reject_recording = false;
  stamps = peer_products = vector_sums = 0;
  moe.run_pair(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true);
  EXPECT(!stamps && peer_products == 2 && vector_sums == 4, "prefetched reduction or timing");
  EXPECT(gates == recorded, "invalid call consumed the prefetched gate");
  // The recording driver leaves the router output at zero.
  EXPECT(counts[0] == Router::used && profile[0] == Router::used, "prefetched prompt did not count each route once");
  for (bool timed : {false, true}) {
    stamps = peer_products = vector_sums = 0;
    for (unsigned c : {0, 1}) norm_writes[c].clear();
    moe.time_products(timed);
    moe.run_pair(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, true, true);
    EXPECT(stamps == (timed ? 4u : 0u) && peer_products == 2 && vector_sums == 4, "compact reduction or timing");
    EXPECT(norm_writes[0].empty() && norm_writes[1].empty(), "repeated a fused prompt norm");
  }
  std::vector<uint8_t> packed(Experts::slot_bytes);
  w.experts.front().tier = Tier::host;
  w.experts.front().slot = UINT32_MAX;
  w.experts.front().data = packed.data();
  for (bool timed : {false, true}) {
    stamps = 0;
    moe.time_products(timed);
    pair.begin();
    for (unsigned c : {0, 1}) moe.prefetch_gate(pair.list(c), c, 0, 1, nullptr);
    pair.run();
    moe.prefetch_stage(0, 1);
    const auto t = moe.run_pair(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true);
    EXPECT(t.staged_host == 1 && t.stage_batches == 1 && stamps == (timed ? 10u : 0u), "prefetch wait or timing");
  }
  for (auto &e : w.experts) {
    e.tier = Tier::disk;
    e.slot = UINT32_MAX;
    e.data = e.data1 = nullptr;
  }
}

void chain_service(ze::Runtime &rt, Router router, Residency &w) {
  // Only the first layer needs a read. Its single CPU batch starts after that read finishes.
  for (auto &e : w.experts) {
    if (!e.layer && !e.id) continue;
    e.tier = Tier::gpu;
    e.slot = e.id;
    e.data = e.data1 = w.trunk.at("norm");
  }
  int32_t ids[Router::used];
  float scores[Router::used]{};
  for (unsigned i = 0; i < Router::used; ++i) ids[i] = i;
  const Routes routes{ids, scores};
  Moe moe(rt, router, w, 1, 1);
  Pair pair(rt, router.hc.lib, Moe::rounds);
  pair.begin();
  joins = signals = 0;
  ready_signals.clear();
  for (unsigned i = 0; i < Moe::layers; ++i) moe.record(pair, i, i, i, {}, {}, &routes, false, 1);
  const bool polling = poll_mask == 3;
  EXPECT(joins == (polling ? 2 * Moe::layers : 0), "poll mask %u launched %u host polling kernels", poll_mask, joins);
  if (!polling) {
    const auto &waits = recordings[&pair.list(0)].waits;
    EXPECT(waits.size() == Moe::layers && waits == recordings[&pair.list(1)].waits, "missing paired answer waits");
    EXPECT(ready_signals.size() == Moe::layers, "missing rank-0 router_ready signals");
  }
  for (unsigned pass : {1, 2}) {
    executed[0] = executed[1] = drained[0] = drained[1] = 0;
    if (pass == 1) pair.submit();
    else {
      moe.prepare_decode(1, false);
      pair.replay_submit();
    }
    moe.service(pair);
    pair.wait();
    if (!polling) {
      EXPECT(signals == pass * Moe::layers, "missed an answer, including on a resident layer");
      for (unsigned c : {0, 1})
        EXPECT(drained[c] == 1 && executed[c] == 1, "expected one submission and drain on card %u", c);
    }
  }
  const auto t = moe.result(0);
  EXPECT(t.disk == 1 && t.cpu_ms > 0 && t.read_ms > 0, "missing disk service");
  EXPECT(std::abs(t.read_overlap_ms - t.read_ms) < 1e-9 &&
         std::abs(t.overlap_ms - (t.read_ms + t.cpu_ms)) < 1e-9,
         "chain read %.6f CPU %.6f, read overlap %.6f union %.6f ms",
         t.read_ms, t.cpu_ms, t.read_overlap_ms, t.overlap_ms);
  EXPECT(moe.result(1).overlap_ms == 0, "resident layer counted host work");
  if (!polling) {
    ids[0] = -1;
    pair.begin();
    ready_signals.clear();
    executed[0] = executed[1] = drained[0] = drained[1] = 0;
    for (unsigned i = 0; i < Moe::layers; ++i) moe.record(pair, i, i, i, {}, {}, &routes, false, 1);
    pair.submit();
    try {
      moe.service(pair);
      EXPECT(false, "accepted bad route");
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()) == "router ID out of range", "lost route error");
    }
    for (unsigned c : {0, 1})
      EXPECT(!stuck && drained[c] == 1 && executed[c] == 1, "failed to release host-event waits on card %u", c);
  }
}

void teardown(ze::Runtime &rt, Router router, Residency &w) {
  probe_timeout = true;
  try {
    Moe moe(rt, router, w, 1, 1);
    EXPECT(false, "missed probe timeout");
  } catch (const std::runtime_error &e) {
    EXPECT(std::string(e.what()) == "probe timeout", "lost probe error");
  }
}
}  // namespace

ze_result_t ZE_APICALL zeEventHostReset(ze_event_handle_t e) {
  if (answers.contains(e)) answers[e] = false;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeEventHostSignal(ze_event_handle_t e) {
  EXPECT(answers.contains(e) && !answers[e], "unexpected or unreset answer");
  answers[e] = true;
  ++signals;
  return ZE_RESULT_SUCCESS;
}

namespace engine::ze {
Runtime::Runtime(uint32_t n, std::function<uint32_t(uint32_t)>, const std::vector<std::string> &) : cards_(n), device_bytes_(n) {
  for (unsigned c = 0; c < n; ++c) cards_[c].host_flag_polling = poll_mask & (1u << c);
}
Runtime::~Runtime() {
  // A lost context leaves its mappings to the OS.
  EXPECT(stuck || regions.empty(), "leaked allocations");
  for (auto [addr, bytes] : regions) munmap(reinterpret_cast<void *>(addr), bytes);
  regions.clear();
}
void *Runtime::alloc_host(size_t bytes, size_t) {
  void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  EXPECT(p != MAP_FAILED, "mmap %zu", bytes);
  regions.emplace(uintptr_t(p), bytes);
  if (lose_stage && !stage) stage = p;
  return p;
}
uint64_t Runtime::vm_block(uint32_t) { return 2ull << 20; }
// The borrowing test touches the first four split slots of one layer.
void *Runtime::vm_reserve(uint32_t, size_t) { return alloc_host(2 * Experts::slot_bytes); }
ze_physical_mem_handle_t Runtime::vm_create(uint32_t, size_t) { return reinterpret_cast<ze_physical_mem_handle_t>(1); }
void Runtime::vm_map(void *, size_t, ze_physical_mem_handle_t) {}
void Runtime::vm_unmap(void *, size_t) {}
void *Runtime::alloc_usm(uint32_t c, size_t bytes, size_t align) { return alloc_device(c, bytes, align); }
void *Runtime::alloc_device(uint32_t c, size_t bytes, size_t) {
  device_bytes_[c] += bytes;
  return alloc_host(bytes);
}
void Runtime::free(void *p) {
  EXPECT(!stuck, "called Runtime::free on a stuck queue");
  if (lose_stage) {
    EXPECT(p == stage && device_bytes_[0] && device_bytes_[1], "expected stage release after trunk upload");
    lose_stage = false;
    mark_stuck();
    throw std::runtime_error("device lost freeing Nano stage");
  }
  const size_t bytes = regions.at(uintptr_t(p));
  EXPECT(!munmap(p, bytes), "munmap");
  regions.erase(uintptr_t(p));
  if (fail_free && bytes == StageBuffers::bytes / 2) {
    fail_free = false;
    throw std::runtime_error("injected buffer release error");
  }
}
Library::Library(Runtime &rt) : rt_(rt) {}
bool Library::peer_access() {
  if (probe_timeout) {
    mark_stuck();
    throw std::runtime_error("probe timeout");
  }
  return true;
}
bool Library::has_module(uint32_t, const std::string &) const { return true; }
Module::~Module() = default;
ze_kernel_handle_t Library::get(uint32_t, const std::string &module, const std::string &name) {
  if (name == "moe_w1_act_a8")
    EXPECT(module.starts_with(rt_.ncards() == 1 ? "moe_mxfp4_w1_g" : "moe_mxfp4_g"),
           "wrong activation module: %s", module.c_str());
  if (name == "moe_down_g") EXPECT(module.starts_with("moe_mxfp4_g"), "wrong W2 module: %s", module.c_str());
  kernel = name;
  return nullptr;
}
EventPool::EventPool(Runtime &, uint32_t n, bool) : events_(n) {
  for (uint32_t i = 0; i < n; ++i) {
    events_[i] = reinterpret_cast<ze_event_handle_t>(&events_[i]);
    if (n == stage_events && !(i & 1u)) answers[events_[i]] = true;
    if (n == 2 * Moe::layers) {
      if (i & 1u) answers[events_[i]] = true;
      else ready_events.insert(events_[i]);
    }
  }
}
void EventPool::synchronize(uint32_t i) const {
  EXPECT(executed[0] == 1 && executed[1] == 1, "event wait before both cards submitted");
  EXPECT((i & 1u) == 0 && i / 2 < ready_signals.size() && ready_signals[i / 2] == events_.at(i),
         "unexpected ready event %u", i);
}
EventPool::~EventPool() {
  for (auto e : events_) {
    answers.erase(e);
    ready_events.erase(e);
  }
}
void check(ze_result_t r, const char *what) { EXPECT(r == ZE_RESULT_SUCCESS, "%s", what); }
bool queue_stuck() { return stuck; }
void mark_stuck() { stuck = true; }
List::List(Runtime &rt, uint32_t c, Kind k, bool, bool order)
    : rt_(rt), card_(c), ordinal_(0), kind_(k), in_order_(order) {}
List::~List() { recordings.erase(this); }
void List::reset_list() {
  EXPECT(!reject_recording, "started a paired list with one IO after prefetch");
  recordings.erase(this);
  parts_.clear();
}
void List::close() {}
void List::execute() {
  ++executed[card_];
  for (auto *word : recordings[this].requests) *word = 1;
}
void List::synchronize() {
  if (check_before_wait)
    EXPECT(check_before_wait->tier == Tier::gpu && check_before_wait->slot == 0, "published before rank %u", card_);
  if (kind_ == regular)
    for (auto e : recordings[this].waits) EXPECT(answers.at(e), "unreleased answer at drain");
  ++drained[card_];
}
void List::split() { parts_.push_back({}); }
void List::execute_part(uint32_t part) {
  if (!part) executed[card_] = drained[card_] = 0;
  EXPECT(part == executed[card_]++ && part <= parts_.size(), "invalid part submission");
}
void List::synchronize_part(uint32_t part) {
  EXPECT(part < executed[card_], "unsubmitted part");
  const auto &waits = recordings[this].waits;
  for (unsigned i = 0; i < part; ++i) EXPECT(answers.at(waits.at(i)), "unreleased answer at drain");
  drained[card_] = part;
}
void List::barrier() {}
void List::timestamp(uint64_t *dst) { *dst = ++stamps; }
void List::signal(ze_event_handle_t e) {
  if (!ready_events.contains(e)) return;
  EXPECT(card_ == 0, "non-zero rank signaled host-event");
  ready_signals.push_back(e);
}
void List::wait(std::initializer_list<ze_event_handle_t> events) {
  for (auto e : events)
    if (answers.contains(e)) recordings[this].waits.push_back(e);
}
void List::fill(void *, const void *, size_t, size_t) {}
void List::copy_rows(void *, size_t, const void *, size_t, size_t, size_t) {
  EXPECT(false, "unexpected pitched copy");
}
void List::copy(void *dst, const void *src, size_t bytes, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  if (fail_upload || fail_copy_rank == int(card_)) {
    fail_copy_rank = -1;
    fail_upload = false;
    throw std::runtime_error("injected trunk copy failure");
  }
  std::memcpy(dst, src, bytes);
}
void List::launch(ze_kernel_handle_t, std::initializer_list<Arg> args, uint32_t, uint32_t, uint32_t,
                  uint32_t, uint32_t, uint32_t, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  if (kernel == "hc_read_norm_bf16")
    norm_writes[card_].push_back(*static_cast<uint16_t *const *>(args.begin()[7].value));
  if (kernel == "mv_xmx_bf16_ks" || kernel == "mv_xmx_bf16")
    projection_inputs[card_].push_back(*static_cast<const uint16_t *const *>(args.begin()[4].value));
  if (kernel == "mv_xmx_bf16_ks" && *static_cast<float *const *>(args.begin()[13].value)) ++peer_products;
  if (kernel == "sum_pair_bf16_v4") ++vector_sums;
  if (kernel == "route_sigmoid") ++gates;
  if (kernel == "moe_w1_act_a8") decode_cache[card_] = *static_cast<const uint8_t *const *>(args.begin()[0].value);
  if (kernel == "moe_decode_join") ++joins;
  if (kernel != "moe_decode_groups") return;
  ++groups;
  if (auto *request = *static_cast<uint32_t *const *>(args.begin()[5].value))
    recordings[this].requests.push_back(request);
  const auto n = *static_cast<const uint32_t *>(args.begin()[3].value);
  const auto count = uintptr_t(*static_cast<uint32_t *const *>(args.begin()[6].value));
  const auto out = uintptr_t(*static_cast<uint32_t *const *>(args.begin()[8].value));
  const auto &[base, bytes] = *std::prev(regions.upper_bound(count));
  EXPECT(out + n * sizeof(MoeGroup) <= base + bytes, "%u decode assignments need %zu metadata bytes, have %zu",
         n, out + n * sizeof(MoeGroup) - count, base + bytes - count);
}
}  // namespace engine::ze

void ffn_tiles() {
  uint32_t counts[FFN::tile / 8 + 2], tiles[2];
  for (uint32_t tail : {0u, 1u, 8u, 9u}) {
    const uint32_t rows = FFN::tile + tail;
    FFN::set_counts(rows, counts, tiles);
    EXPECT(FFN::tile_count(rows) == 1 + unsigned(tail != 0) && tiles[0] == FFN::tile && (!tail || tiles[1] == tail),
           "wrong FFN tile counts: %u rows", rows);
    EXPECT(counts[(rows - 1) / 8] == (rows - 1) % 8 + 1, "wrong final matvec count: %u rows", rows);
  }
}

void exercise(uint32_t cards = 2) {
  ze::Runtime rt(cards);
  ze::Library lib(rt);
  auto w = weights(rt, cards == 2 && poll_mask == 3);
  for (unsigned l = 0; l < Moe::layers; ++l)
    for (auto suffix : {"shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight", "gate.weight",
                        "router_biases", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
                        "routed_expert_norm.weight", "ffn_connection.reader.read_logit", "ffn_norm.weight",
                        "shared_experts.w1.weight", "shared_experts.w2.weight"})
      w.trunk[layer_prefix(l) + suffix] = w.trunk.at("norm");
  Router router{{lib, w, 0, Router::E, 3, 1e-5f, 1.f}, 1.f};
  if (cards == 1) return single_shortcut(rt, router, w);
  w.trunk1 = w.trunk;
  w.draft_experts.assign(w.experts.begin(), w.experts.begin() + Router::experts);
  if (poll_mask == 3) {
    capacity(rt, router, w);
    borrowed_slots(rt, router, w);
    exchanges(rt, router, w);
    decode_norms(rt, router, w);
    projection_failure(rt, router, w);
    prefetch_cards(rt, router, w);
  }
  chain_service(rt, router, w);
  if (w.vm_backed())
    for (unsigned c : {0, 1})
      for (const auto &region : w.vm_cache_regions(c)) rt.free(region.va);
  if (poll_mask) return;
  const auto live = regions.size();
  fail_free = true;
  { Moe moe(rt, router, w, 1, 1); }
  EXPECT(!fail_free && regions.size() == live, "buffer release error skipped other allocations");
  teardown(rt, router, w);
}

int main() {
  ffn_tiles();
  if (const std::string missing = missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("the CPU lacks " + missing + ", which the tests' ggml build uses");
  exercise(1);
  {
    ze::Runtime rt(2);
    lose_stage = true;
    try {
      auto w = weights(rt);
      EXPECT(false, "Nano load succeeded after device loss freeing the stage");
    } catch (const std::runtime_error &e) {
      EXPECT(!lose_stage && stuck && std::string(e.what()) == "device lost freeing Nano stage", "%s", e.what());
    }
  }
  stuck = false;
  {
    ze::Runtime rt(2);
    auto w = weights(rt);
    w.release_device(rt);
    const auto live = regions.size();
    fail_upload = true;
    try {
      w.reload_device(rt);
      EXPECT(false, "missed a failed wake");
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()) == "injected trunk copy failure", "%s", e.what());
    }
    EXPECT(w.asleep() && w.trunk.empty() && w.trunk1.empty() && regions.size() == live,
           "failed wake retained partial device state");
    w.reload_device(rt);
    EXPECT(!w.asleep() && w.trunk.contains("norm") && w.trunk1.contains("norm"), "wake retry lost trunk");
  }
  for (unsigned mask : {3, 1, 2, 0}) {
    poll_mask = mask;
    exercise();
  }
}
