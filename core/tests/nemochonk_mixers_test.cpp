// Run the mixer host code with a recording Level Zero layer. No kernel executes.
#include <sys/mman.h>

#include <map>
#include <string>

#include "models/nemochonk/mixers.h"
#include "test_util.h"

namespace {

bool probe_result, expect_peer;
unsigned probes, copies, stores;
std::string kernel;
struct Region {
  int card;
  size_t bytes;
};
std::map<uintptr_t, Region> regions;

void *allocate(int card, size_t bytes) {
  // Reserve the real scratch sizes but only back pages touched by host commands.
  void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  EXPECT(p != MAP_FAILED, "mmap %zu", bytes);
  regions.emplace(uintptr_t(p), Region{card, bytes});
  return p;
}

void check_destination(uint32_t sender, const void *dst) {
  const auto it = regions.upper_bound(uintptr_t(dst));
  EXPECT(it != regions.begin(), "unknown exchange destination");
  const auto &[base, region] = *std::prev(it);
  EXPECT(uintptr_t(dst) - base < region.bytes, "exchange outside allocation");
  const int expected = expect_peer ? 1 - int(sender) : -1;
  EXPECT(region.card == expected, "%s from card %u went to card %d, expected %d (-1 is host)",
         kernel.c_str(), sender, region.card, expected);
}

}  // namespace

ze_result_t ZE_APICALL zeEventHostReset(ze_event_handle_t) { return ZE_RESULT_SUCCESS; }

namespace engine::ze {

Runtime::Runtime(uint32_t n) : cards_(n) {}
Runtime::~Runtime() { EXPECT(regions.empty(), "leaked mixer storage"); }
void *Runtime::alloc_device(uint32_t c, size_t bytes, size_t) { return allocate(int(c), bytes); }
void *Runtime::alloc_host(size_t bytes, size_t) { return allocate(-1, bytes); }
void Runtime::free(void *p) {
  EXPECT(!munmap(p, regions.at(uintptr_t(p)).bytes), "munmap");
  regions.erase(uintptr_t(p));
}
bool Runtime::peer_access(uint32_t a, uint32_t b, Library *lib, std::string *why) {
  EXPECT(a == 0 && b == 1 && lib && why, "expected a verified two-card probe");
  ++probes;
  if (!probe_result) *why = "injected peer store mismatch";
  return probe_result;
}
Library::Library(Runtime &rt) : rt_(rt) {}
Module::~Module() = default;
ze_kernel_handle_t Library::get(uint32_t, const std::string &, const std::string &name) {
  kernel = name;
  return nullptr;
}
EventPool::EventPool(Runtime &, uint32_t n, bool) : events_(n, reinterpret_cast<ze_event_handle_t>(this)) {}
EventPool::~EventPool() = default;
void check(ze_result_t r, const char *what) { EXPECT(r == ZE_RESULT_SUCCESS, "%s", what); }
List::List(Runtime &rt, uint32_t c, Kind k, bool, bool order)
    : rt_(rt), card_(c), ordinal_(0), kind_(k), in_order_(order) {}
List::~List() = default;
void List::reset_list() {}
void List::close() {}
void List::execute() {}
void List::synchronize() {}
void List::barrier() {}
void List::timestamp(uint64_t *) {}
void List::signal(ze_event_handle_t) {}
void List::wait(std::initializer_list<ze_event_handle_t>) {}
void List::fill(void *dst, const void *pattern, size_t, size_t bytes) {
  EXPECT(*static_cast<const uint32_t *>(pattern) == 0, "unexpected fill");
  std::memset(dst, 0, bytes);
}
void List::copy_rows(void *, size_t, const void *, size_t, size_t, size_t) {
  EXPECT(false, "unexpected pitched copy");
}
void List::copy(void *dst, const void *src, size_t bytes, ze_event_handle_t event,
                std::initializer_list<ze_event_handle_t>) {
  if (event) {
    check_destination(card_, dst);
    ++copies;
  }
  std::memcpy(dst, src, bytes);
}
void List::launch(ze_kernel_handle_t, std::initializer_list<Arg> args, uint32_t, uint32_t, uint32_t,
                  uint32_t, uint32_t, uint32_t, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  if (kernel != "mv_xmx_bf16_ks" && kernel != "gemm") return;
  const auto &y2 = args.begin()[kernel == "gemm" ? 12 : 13];
  const void *peer;
  std::memcpy(&peer, y2.value, sizeof(peer));
  if (peer) {
    check_destination(card_, peer);
    ++stores;
  }
}

}  // namespace engine::ze

namespace engine::nemochonk {

// Supply only the schedule and weight names looked up while recording.
Residency::Residency(ze::Runtime &rt, const Weights &, const std::vector<LayerPlan> &, std::span<const SplitTensor>)
    : reader_({}, 1), backing_(reader_, 1, 4096) {
  static uint8_t data[GDP::V * sizeof(uint16_t)];
  for (uint32_t i = 0; i < 40; ++i)
    trunk[layer_prefix(i) + "attention." + (i < 8 ? "indexer.wk.weight" : "w_decay.weight")] = data;
  for (auto i : {0u, 8u})
    for (auto name : {"wq.weight", "wk.weight", "wv.weight", "wo.weight", "wo_gate.weight", "w_beta.weight",
                      "o_norm.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "decay.A_log",
                      "decay.dt_bias", "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.q_input_norm.weight",
                      "indexer.q_input_norm.bias", "indexer.wq_b.weight", "indexer.weights_proj.weight"})
      trunk[layer_prefix(i) + "attention." + name] = data;
  if (rt.ncards() == 2) trunk1 = trunk;
}
void Residency::Free::operator()(uint8_t *) const noexcept { std::abort(); }

void exchanges(bool disabled, bool available) {
  setenv("ENGINE_NO_P2P", disabled ? "1" : "0", 1);
  probe_result = available;
  expect_peer = available && !disabled;
  probes = copies = stores = 0;
  ze::Runtime rt(2);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  Mixers m(rt, lib, weights, 4096, 16);
  std::vector<uint16_t> a(16 * GDP::E), b(a.size());
  for (auto layer : {0u, 8u}) {
    for (auto rows : {1u, 4u, 16u})
      m.run_pair(layer, 2048, rows, rows != 1, a.data(), b.data(), a.data(), b.data());
  }
  EXPECT(probes == unsigned(!disabled), "unexpected peer probe count %u", probes);
  EXPECT(stores == 8 && copies == 10, "expected both projections, short prompts and sparse candidates: %u stores, %u copies",
         stores, copies);
}

}  // namespace engine::nemochonk

int main() {
  unsetenv("NANO_ATTN_FP32");
  engine::nemochonk::exchanges(true, true);
  engine::nemochonk::exchanges(false, false);
  engine::nemochonk::exchanges(false, true);
}
