// Record Nano MoE lists against a CPU allocation tracker. No kernel executes.
#include <sys/mman.h>
#include <unistd.h>

#include "models/nemochonk/experts.h"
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
bool stuck, probe_timeout, fail_free;
bool reject_recording;
unsigned gates;
std::map<const ze::List *, std::vector<uint32_t *>> requests;

template <class F>
void invalid(F f, const char *what) {
  try {
    f();
    EXPECT(false, "accepted %s", what);
  } catch (const std::invalid_argument &) {
  }
}

// Alias all expert planes in a sparse shard. Only the trunk is loaded at open.
Residency weights(ze::Runtime &rt) {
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
  return Residency(rt, w, plan, split);
}

void capacity(ze::Runtime &rt, Router router, Residency &w) {
  auto &lib = router.hc.lib;
  Pair pair(rt, lib, Moe::rounds);
  Moe moe(rt, router, w, 1, 1);
  pair.begin();
  moe.record(pair, 0, 0, 0, {}, {}, nullptr, false, 8);
  EXPECT(groups == 2, "missing decode on one or both cards");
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
  Moe moe(rt, router, w, 1, 1);
  EXPECT(moe.can_prefetch(), "expected whole-layer prefetch");
  Pair pair(rt, router.hc.lib, 1);
  pair.begin();
  for (unsigned c : {0, 1}) moe.prefetch_gate(pair.list(c), c, 0, 1, nullptr);
  pair.run();
  moe.prefetch_stage(0, 1);
  const auto recorded = gates;
  reject_recording = true;
  invalid([&] { moe.run(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, true); }, "single-card prefetched run");
  reject_recording = false;
  moe.run_pair(0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true);
  EXPECT(gates == recorded, "invalid call consumed the prefetched gate");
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
  for (unsigned i = 0; i < Moe::layers; ++i) moe.record(pair, i, i, i, {}, {}, &routes, false, 1);
  pair.submit();
  moe.service(pair);
  pair.wait();
  const auto t = moe.result(0);
  EXPECT(t.disk == 1 && t.cpu_ms > 0 && t.read_ms > 0, "missing disk service");
  EXPECT(std::abs(t.read_overlap_ms - t.read_ms) < 1e-9 &&
         std::abs(t.overlap_ms - (t.read_ms + t.cpu_ms)) < 1e-9,
         "chain read %.6f CPU %.6f, read overlap %.6f union %.6f ms",
         t.read_ms, t.cpu_ms, t.read_overlap_ms, t.overlap_ms);
  EXPECT(moe.result(1).overlap_ms == 0, "resident layer counted host work");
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

ze_result_t ZE_APICALL zeEventHostReset(ze_event_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t ZE_APICALL zeEventHostSignal(ze_event_handle_t) { return ZE_RESULT_SUCCESS; }

namespace engine::ze {
Runtime::Runtime(uint32_t n) : cards_(n), device_bytes_(n) {}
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
  return p;
}
void *Runtime::alloc_device(uint32_t c, size_t bytes, size_t) {
  device_bytes_[c] += bytes;
  return alloc_host(bytes);
}
void Runtime::free(void *p) {
  EXPECT(!stuck, "called Runtime::free after peer probe marked queue stuck");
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
Module::~Module() = default;
ze_kernel_handle_t Library::get(uint32_t, const std::string &, const std::string &name) {
  kernel = name;
  return nullptr;
}
EventPool::EventPool(Runtime &, uint32_t n, bool) : events_(n, reinterpret_cast<ze_event_handle_t>(this)) {}
EventPool::~EventPool() = default;
void check(ze_result_t r, const char *what) { EXPECT(r == ZE_RESULT_SUCCESS, "%s", what); }
bool queue_stuck() { return stuck; }
void mark_stuck() { stuck = true; }
List::List(Runtime &rt, uint32_t c, Kind k, bool, bool order)
    : rt_(rt), card_(c), ordinal_(0), kind_(k), in_order_(order) {}
List::~List() { requests.erase(this); }
void List::reset_list() {
  EXPECT(!reject_recording, "started a paired list with one IO after prefetch");
  requests.erase(this);
}
void List::close() {}
void List::execute() {
  for (auto *word : requests[this]) *word = 1;
}
void List::synchronize() {}
void List::barrier() {}
void List::timestamp(uint64_t *) {}
void List::signal(ze_event_handle_t) {}
void List::wait(std::initializer_list<ze_event_handle_t>) {}
void List::fill(void *, const void *, size_t, size_t) {}
void List::copy_rows(void *, size_t, const void *, size_t, size_t, size_t) {
  EXPECT(false, "unexpected pitched copy");
}
void List::copy(void *dst, const void *src, size_t bytes, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  std::memcpy(dst, src, bytes);
}
void List::launch(ze_kernel_handle_t, std::initializer_list<Arg> args, uint32_t, uint32_t, uint32_t,
                  uint32_t, uint32_t, uint32_t, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  if (kernel == "route_sigmoid") ++gates;
  if (kernel != "moe_decode_groups") return;
  ++groups;
  if (auto *request = *static_cast<uint32_t *const *>(args.begin()[5].value)) requests[this].push_back(request);
  const auto n = *static_cast<const uint32_t *>(args.begin()[3].value);
  const auto count = uintptr_t(*static_cast<uint32_t *const *>(args.begin()[6].value));
  const auto out = uintptr_t(*static_cast<uint32_t *const *>(args.begin()[8].value));
  const auto &[base, bytes] = *std::prev(regions.upper_bound(count));
  EXPECT(out + n * sizeof(MoeGroup) <= base + bytes, "%u decode assignments need %zu metadata bytes, have %zu",
         n, out + n * sizeof(MoeGroup) - count, base + bytes - count);
}
}  // namespace engine::ze

int main() {
  ze::Runtime rt(2);
  ze::Library lib(rt);
  auto w = weights(rt);
  for (unsigned l = 0; l < Moe::layers; ++l)
    for (auto suffix : {"shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight", "gate.weight",
                        "router_biases", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
                        "routed_expert_norm.weight", "ffn_connection.reader.read_logit", "ffn_norm.weight",
                        "shared_experts.w1.weight", "shared_experts.w2.weight"})
      w.trunk[layer_prefix(l) + suffix] = w.trunk.at("norm");
  w.trunk1 = w.trunk;
  w.draft_experts.assign(w.experts.begin(), w.experts.begin() + Router::experts);
  Router router{{lib, w, 0, Router::E, 3, 1e-5f, 1.f}, 1.f};
  capacity(rt, router, w);
  projection_failure(rt, router, w);
  prefetch_cards(rt, router, w);
  chain_service(rt, router, w);
  const auto live = regions.size();
  fail_free = true;
  { Moe moe(rt, router, w, 1, 1); }
  EXPECT(!fail_free && regions.size() == live, "buffer release error skipped other allocations");
  teardown(rt, router, w);
}
