// Run the mixer host code with a recording Level Zero layer. No kernel executes.
#include <sys/mman.h>

#include <algorithm>
#include <map>
#include <string>

#include "models/nemochonk/mixers.h"
#include "models/nemochonk/mqa.h"
#include "test_util.h"

namespace {

bool probe_result, expect_peer, stuck, fail_wait;
unsigned probes, copies, stores;
const uint32_t *table;
uint32_t stride;
std::string kernel;
std::vector<std::string> attention;
const StepPlan *decode;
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

bool queue_stuck() { return stuck; }
void mark_stuck() { stuck = true; }
Runtime::Runtime(uint32_t n, std::function<uint32_t(uint32_t)>) : cards_(n) {}
Runtime::~Runtime() { EXPECT(regions.empty(), "leaked mixer storage"); }
void *Runtime::alloc_device(uint32_t c, size_t bytes, size_t) { return allocate(int(c), bytes); }
void *Runtime::alloc_host(size_t bytes, size_t) { return allocate(-1, bytes); }
void Runtime::free(void *p) {
  EXPECT(!queue_stuck(), "mixer freed memory after the queue got stuck");
  EXPECT(!munmap(p, regions.at(uintptr_t(p)).bytes), "munmap");
  regions.erase(uintptr_t(p));
}
uint64_t Runtime::vm_block(uint32_t) { return 2ull << 20; }
void *Runtime::vm_reserve(uint32_t c, size_t bytes) { return allocate(int(c), bytes); }
ze_physical_mem_handle_t Runtime::vm_create(uint32_t, size_t) { return reinterpret_cast<ze_physical_mem_handle_t>(1); }
void Runtime::vm_map(void *, size_t, ze_physical_mem_handle_t) {}
void Runtime::vm_unmap(void *, size_t) {}
void Runtime::free_card(uint32_t) {}
bool Runtime::peer_access(uint32_t a, uint32_t b, Library *lib, std::string *why) {
  EXPECT(a == 0 && b == 1 && lib && why, "expected a verified two-card probe");
  ++probes;
  if (!probe_result) *why = "injected peer store mismatch";
  return probe_result;
}
Library::Library(Runtime &rt) : rt_(rt) {}
bool Library::peer_access() { return rt_.ncards() == 2 && expect_peer; }
bool Library::has_module(uint32_t, const std::string &) const { return true; }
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
void List::synchronize() {
  if (fail_wait && kind_ == regular) throw std::runtime_error("injected fence timeout");
}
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
  if (kernel == "attn_store" || kernel == "attn_store_fp8") {
    table = *static_cast<const uint32_t *const *>(args.begin()[4].value);
    stride = *static_cast<const uint32_t *>(args.begin()[5].value);
  }
  if (kernel.starts_with("attn_split")) {
    decode = *static_cast<const StepPlan *const *>(args.begin()[9].value);
    attention.push_back(kernel);
  }
  if (kernel.starts_with("attn_merge") || kernel.starts_with("p_attn_")) attention.push_back(kernel);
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
Residency::Residency(ze::Runtime &rt, const Weights &, const std::vector<LayerPlan> &, std::span<const SplitTensor>, bool, bool)
    : reader_({}, 1), backing_(reader_, 1, 4096) {
  static uint8_t data[GDP::V * sizeof(uint16_t)];
  for (uint32_t i = 0; i < 40; ++i)
    trunk[layer_prefix(i) + "attention." + (i < 8 ? "indexer.wk.weight" : "w_decay.weight")] = data;
  for (uint32_t i = 0; i <= 8; ++i)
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
  EXPECT(probes == 0, "mixer repeated the library's peer probe");
  EXPECT(stores == (expect_peer ? 8u : 0u) && copies == (expect_peer ? 10u : 18u),
         "peer access %d: got %u direct stores and %u copies", expect_peer, stores, copies);
}

void page_classes(uint32_t cards, uint32_t expected) {
  ze::Runtime rt(cards);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  Mixers m(rt, lib, weights, 2052, 8, 3);
  EXPECT(m.pages_per_slot() == expected, "%u cards: got %u pages per slot, expected %u",
         cards, m.pages_per_slot(), expected);
  EXPECT(m.kv_pages() == 3 * expected, "wrong standalone pool size");
  std::vector<uint16_t> a(8 * GDP::E), b(a.size());
  table = nullptr;
  if (cards == 2)
    m.run_pair(0, 2051, 1, false, a.data(), b.data(), a.data(), b.data(), 2);
  else
    m.run(0, 2051, 1, false, a.data(), b.data(), nullptr, 2);
  EXPECT(table && stride == expected, "wrong device table stride");
  for (uint32_t i = 0; i < expected; ++i)
    EXPECT(table[i] == 2 * expected + i, "wrong standalone mapping at %u", i);
  const uint32_t id = expected - 1;
  m.set_pages(2, expected - 1, &id, 1);
  EXPECT(table[expected - 1] == id, "last logical page did not map");
  try {
    m.set_pages(2, expected, &expected, 1);
    EXPECT(false, "mapped beyond the slot");
  } catch (const std::invalid_argument &) {}
  if (cards == 2) {
    bool parity_threw = false;
    try {
      const uint32_t bad_parity = 1;
      m.set_pages(2, 0, &bad_parity, 1);
    } catch (const std::runtime_error &) {
      parity_threw = true;
    }
    EXPECT(parity_threw, "set_pages accepted wrong parity page");
  }
  try {
    Mixers too_small(rt, lib, weights, 2052, 8, 3, expected - 1);
    EXPECT(false, "accepted a pool smaller than one slot");
  } catch (const std::invalid_argument &) {}
}

void live_cells(uint32_t context, size_t expected, bool fp8 = false) {
  ze::Runtime rt(1);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  weights.target_cache = {fp8, fp8};
  Mixers m(rt, lib, weights, context, 8);
  std::vector<uint16_t> a(8 * GDP::E);
  for (uint32_t layer = 0; layer < 8; ++layer) m.run(layer, 0, 1, false, a.data(), a.data());
  std::vector<uint8_t> cells;
  const auto state = m.state_hash(0, 1, &cells);
  EXPECT(cells.size() == expected && state.page_bytes == expected,
         "one live token at context %u: got %zu bytes, expected %zu", context, cells.size(), expected);
  EXPECT(m.state_hash(0, 1).page_bytes == KV_PAGE_CELLS * expected, "wrong whole-page audit size");
}

void packed_writer(uint32_t cards, bool fp32, bool fp8 = false) {
  setenv("NANO_ATTN_FP32", fp32 ? "1" : "0", 1);
  ze::Runtime rt(cards);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  weights.target_cache = {fp8, fp8};
  Mixers m(rt, lib, weights, 32, 8, 2);
  std::vector<uint16_t> a(8 * GDP::E), b(a.size());
  auto record = [&](uint32_t rows, bool prompt, uint32_t slot) {
    attention.clear();
    decode = nullptr;
    if (cards == 2)
      m.run_pair(0, 16, rows, prompt, a.data(), b.data(), a.data(), b.data(), slot);
    else
      m.run(0, 16, rows, prompt, a.data(), a.data(), nullptr, slot);
  };
  record(1, false, 1);
  const auto solo = attention;
  record(2, true, 0);
  const auto *kernel_name = fp8 ? "p_attn_fp8" : fp32 ? "p_attn_fp32" : "p_attn_xmx";
  EXPECT(attention == std::vector<std::string>(cards, kernel_name), "wrong prompt kernels");
  EXPECT(table[0] == 0, "wrong companion slot");
  record(1, true, 1);
  EXPECT(attention == solo, "packed writer and solo decode took different attention paths");
  EXPECT(attention.size() == 2 * cards, "packed writer (cards=%u): expected split and merge per card, got %s",
         cards, attention.empty() ? "nothing" : attention.front().c_str());
  std::string split = cards == 1 ? "attn_split" : "attn_split8";
  if (fp8) split += "_fp8";
  for (uint32_t c = 0; c < cards; ++c)
    EXPECT(attention[2 * c] == split &&
           attention[2 * c + 1] == (cards == 1 ? "attn_merge" : "attn_merge8"), "wrong decode kernels");
  EXPECT(decode && decode->nrows == 1 && decode->rows[0].pos == 16 && decode->rows[0].slot == 0 && table[0] == 8,
         "wrong rebased writer plan");
}


void kv_disk_roundtrip(uint32_t cards, uint32_t context) {
  ze::Runtime rt(cards);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  Mixers m(rt, lib, weights, context, 8, 2);
  const uint64_t pb = m.kv_page_bytes();
  const uint64_t expected_kv = 8ull * 2ull * KV_PAGE_CELLS * MQA::D * sizeof(uint16_t);
  const uint64_t expected_idx = (cards == 2 || context > MQA::budget)
                                    ? 8ull * KV_PAGE_CELLS * 128ull * sizeof(uint16_t)
                                    : 0;
  EXPECT(pb == expected_kv + expected_idx, "unexpected kv_page_bytes: got %llu expected %llu",
         (unsigned long long)pb, (unsigned long long)(expected_kv + expected_idx));
  const uint32_t pages[] = {0, cards == 2 ? 3u : 2u};
  std::vector<uint8_t> src(2 * pb), dst(2 * pb);
  for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t((i * 131 + 7) & 0xff);
  m.write_pages(pages, 2, src.data());
  m.read_pages(pages, 2, dst.data());
  EXPECT(dst == src, "kv disk round-trip mismatch (cards=%u ctx=%u)", cards, context);
  bool threw = false;
  try {
    const uint32_t bad = m.kv_pages();
    m.read_pages(&bad, 1, dst.data());
  } catch (const std::runtime_error &) {
    threw = true;
  }
  EXPECT(threw, "read_pages accepted out-of-range page");
}

void mixed_cache_pages(bool vm) {
  ze::Runtime rt(2);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  weights.target_cache = {true, false};
  weights.draft_cache = {false, true};
  weights.draft_experts.emplace_back();
  weights.trunk[layer_prefix(draft_layer) + "attention.indexer.wk.weight"] = nullptr;
  Mixers m(rt, lib, weights, 4096, 8, 1, 0, vm);
  const size_t expected = KV_PAGE_CELLS * (8 * (2 * 264 + 256) + 2 * 512 + 132);
  EXPECT(m.kv_page_bytes() == expected, "wrong mixed target/draft page size");
  const uint32_t pages[] = {1, m.kv_pages() - 1};
  std::vector<uint8_t> source(2 * expected), result(source.size());
  for (size_t i = 0; i < expected; ++i) source[i] = uint8_t(i % 251 + 1);
  m.write_pages(pages, 2, source.data());
  m.copy_page(pages[1], pages[0], 3);
  m.read_pages(pages, 2, result.data());
  size_t offset = 0;
  auto plane = [&](size_t bytes) {
    std::copy_n(source.begin() + offset, 3 * bytes, source.begin() + expected + offset);
    offset += KV_PAGE_CELLS * bytes;
  };
  for (int layer = 0; layer < 9; ++layer) {
    plane(layer < 8 ? 264 : 512);
    plane(layer < 8 ? 264 : 512);
    plane(layer < 8 ? 256 : 132);
  }
  EXPECT(result == source, "wrong mixed target/draft partial page copy");
  if (!vm) return;
  const auto &spec = m.vm_kv_specs();
  EXPECT(spec.size() == 27 && spec[0].unit == 264 * KV_PAGE_CELLS && spec[2].unit == 256 * KV_PAGE_CELLS &&
         spec[24].unit == 512 * KV_PAGE_CELLS && spec[26].unit == 132 * KV_PAGE_CELLS && spec[26].div == 2,
         "wrong target or draft VM block accounting");
  for (uint32_t card = 0; card < 2; ++card)
    for (const auto &r : m.vm_kv_regions(card)) rt.free(r.va);
}

void dense_vm_pages() {
  ze::Runtime rt(1);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  Mixers m(rt, lib, weights, MQA::budget, 8, 1, 0, true);
  EXPECT(m.vm_kv_regions(0).size() == 16, "dense attention needs only K and V");
  const size_t expected = 8 * 2 * KV_PAGE_CELLS * MQA::D * sizeof(uint16_t);
  EXPECT(m.kv_page_bytes() == expected, "wrong dense KV page size");
  std::vector<uint16_t> a(8 * GDP::E);
  attention.clear();
  m.run(0, 0, 1, false, a.data(), a.data());
  EXPECT(attention.size() == 2 && attention.front() == "attn_split", "missing dense attention");
  const uint32_t src = 0, dst = 1;
  std::vector<uint8_t> page(expected), copy(expected);
  for (size_t i = 0; i < expected; ++i) page[i] = uint8_t(i / (MQA::D * sizeof(uint16_t)) + 1);
  m.write_pages(&src, 1, page.data());
  m.copy_page(dst, src, KV_PAGE_CELLS);
  m.read_pages(&dst, 1, copy.data());
  EXPECT(copy == page, "dense VM page copy mismatch");
  EXPECT(m.state_hash(0, 1).page_bytes == expected, "missing dense KV audit data");
  for (const auto &r : m.vm_kv_regions(0)) rt.free(r.va);
}

void vm_kv_regions_check() {
  ze::Runtime rt(2);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  Mixers m(rt, lib, weights, 4096, 64, 1, 0, true);
  EXPECT(m.vm_kv_specs().size() == 24, "expected 8 layers x (K, V, index) VM regions, got %zu",
         m.vm_kv_specs().size());
  EXPECT(m.vm_kv_regions(0).size() == 24 && m.vm_kv_regions(1).size() == 24, "card region count mismatch");
  for (uint32_t c = 0; c < 2; ++c)
    for (const auto &r : m.vm_kv_regions(c)) {
      EXPECT(r.va != nullptr && r.fixed > 0, "invalid VM region");
      rt.free(r.va);
    }
}

void stuck_teardown() {
  ze::Runtime rt(2);
  ze::Library lib(rt);
  Residency weights(rt, {}, {});
  try {
    Mixers m(rt, lib, weights, 32, 8);
    std::vector<uint16_t> a(8 * GDP::E), b(a.size());
    fail_wait = true;
    m.run_pair(0, 0, 1, false, a.data(), b.data(), a.data(), b.data());
    EXPECT(false, "ignored fence timeout");
  } catch (const std::runtime_error &e) {
    EXPECT(std::string(e.what()) == "injected fence timeout" && ze::queue_stuck(), "unexpected failure: %s", e.what());
  }
  // The driver cannot reclaim these buffers safely. Release only the fixture's mappings.
  for (const auto &[base, region] : regions)
    EXPECT(!munmap(reinterpret_cast<void *>(base), region.bytes), "munmap after timeout");
  regions.clear();
}

}  // namespace engine::nemochonk

int main() {
  unsetenv("NANO_ATTN_FP32");
  engine::nemochonk::exchanges(true, true);
  engine::nemochonk::exchanges(false, false);
  engine::nemochonk::exchanges(false, true);
  engine::nemochonk::page_classes(1, 513);
  engine::nemochonk::page_classes(2, 514);
  engine::nemochonk::live_cells(2048, 8192);
  engine::nemochonk::live_cells(2052, 10240);
  engine::nemochonk::live_cells(2048, 8 * 2 * 264, true);
  engine::nemochonk::live_cells(2052, 8 * (2 * 264 + 132), true);
  engine::nemochonk::mixed_cache_pages(false);
  engine::nemochonk::mixed_cache_pages(true);
  for (auto cards : {1u, 2u}) {
    engine::nemochonk::packed_writer(cards, false);
    engine::nemochonk::packed_writer(cards, true);
    engine::nemochonk::packed_writer(cards, false, true);
    engine::nemochonk::packed_writer(cards, true, true);
  }
  engine::nemochonk::kv_disk_roundtrip(1, 2048);
  engine::nemochonk::kv_disk_roundtrip(1, 4096);
  engine::nemochonk::kv_disk_roundtrip(2, 4096);
  engine::nemochonk::dense_vm_pages();
  engine::nemochonk::vm_kv_regions_check();
  engine::nemochonk::stuck_teardown();
}
