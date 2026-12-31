#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <span>
#include <vector>

#include "models/shared/kv_share_vm.h"

namespace {
void check(bool ok, const char *msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::abort();
  }
}

void refill_across_blocks() {
  engine::shared::KvShareVm<uint64_t> vm;
  vm.blk = 4;
  const engine::shared::BankLayout banks({{0, 0, 3, 1, 8, 16, 8}, {1, 1, 2, 1, 8, 8, 8}}, {0, 1, 2});
  vm.banks = banks;
  vm.slot_bytes = {7, 2};
  vm.cards.resize(1);
  uint8_t wide[24]{}, narrow[4]{};
  vm.cards[0].cache = {{wide, 0, {}}, {narrow, 0, {}}};
  vm.cards[0].spare = {1, 2, 3};
  std::vector<int32_t> a = {-1, -1, -1}, b = {-1, -1};
  std::vector<uint32_t> ua = {0, 1, 2}, ub = {0, 1};
  std::vector<std::span<const int32_t>> slots = {a, b};
  std::vector<std::span<const uint32_t>> uncached = {ua, ub};
  const std::vector<float> use = {9, 8, 0, 7, 6};

  check(vm.cache_slots(0, 7) == 3 && vm.cache_slots(1, 7) == 2, "capacity stops at each bank's width");
  try {
    vm.map_cache_for_slot(1, 2);
    check(false, "accepted a slot outside the bank");
  } catch (const std::invalid_argument &) {
  }
  vm.cards.push_back(vm.cards.front());
  vm.cards.back().spare.resize(1);
  try {
    vm.map_cache_for_slot(0, 0);
    check(false, "accepted a mapping beyond the second rank's spare blocks");
  } catch (const std::logic_error &) {
    check(vm.cards.front().spare.size() == 3 && vm.remapper.empty(), "partial mapping on a short rank");
  }
  vm.cards.pop_back();

  const auto first = vm.plan_refills(use, slots, uncached, 2);
  check(first.size() == 2 && first[0].layer == 0 && first[0].expert == 0 && first[0].slot == 0,
        "the hottest expert fits across two blocks");
  check(first[1].layer == 1 && first[1].expert == 0 && first[1].slot == 0,
        "only the narrower expert fits in the last block");
  for (const auto &r : first) vm.map_cache_for_slot(r.layer, r.slot);
  check(vm.spare_blocks() == 0 && vm.cache_slots_now(0) == 1 && vm.cache_slots_now(1) == 2,
        "planned and mapped block counts agree");

  a[0] = b[0] = 0;
  for (auto &ids : uncached) ids = ids.subspan(1);
  const auto next = vm.plan_refills(use, slots, uncached, 2);
  check(next.size() == 1 && next[0].layer == 1 && next[0].expert == 1 && next[0].slot == 1,
        "a vacant mapped slot needs no spare blocks");
  check(!vm.map_cache_for_slot(next[0].layer, next[0].slot), "reusing a mapped slot moves no blocks");
}

void unequal_ranks_map_only_needed_blocks() {
  for (bool reverse : {false, true}) {
    engine::shared::KvShareVm<uint64_t> vm;
    vm.blk = 2ull << 20;
    vm.banks = {1, 8};
    const uint64_t wide_slot = 2ull << 20, narrow_slot = 1ull << 20;
    vm.slot_bytes = {reverse ? narrow_slot : wide_slot};
    vm.second_slot = reverse ? wide_slot : narrow_slot;
    vm.kv_specs = {{1ull << 20, 1, 16}};
    vm.cards.resize(2);
    uint64_t h = 1;
    for (size_t c = 0; c < 2; ++c) {
      vm.cards[c].kv.push_back({reinterpret_cast<uint8_t *>(0x10000000ull + c * 0x1000000ull), 2 * vm.blk, {}});
      vm.cards[c].cache.push_back({reinterpret_cast<uint8_t *>(0x20000000ull + c * 0x1000000ull), 0, {}});
      for (int i = 0; i < 4; ++i) vm.cards[c].spare.push_back(h++);
    }
    const size_t w = reverse ? 1 : 0, n = 1 - w;
    check(vm.map_cache_for_slot(0, 3), "mapped four slots on unequal pair");
    check(vm.cards[w].cache[0].blocks.size() == 4, "wider rank maps 4 blocks");
    check(vm.cards[n].cache[0].blocks.size() == 2, "narrower rank maps only 2 blocks");
    check(vm.cards[n].spare.size() == 2 && vm.spare_blocks() == 0, "narrower rank keeps unused blocks in spare");
    check(vm.cache_slots_now(0) == 4, "common slot capacity matches 4 slots");

    std::vector<int32_t> s0 = {0, 1, 2, 3, -1, -1, -1, -1};
    std::vector<std::span<const int32_t>> slots = {s0};
    std::vector<float> use = {4, 3, 2, 1, 0, 0, 0, 0};
    const auto evicts = vm.plan_evict_for_kv(6, use, slots);
    check(!evicts.empty(), "eviction frees blocks on wider rank");
    vm.commit_evict_unmap(evicts, 6);
    check(vm.own_pages() == 6, "KV grew after unequal eviction");
    check(vm.total_blocks(0) == 4 && vm.total_blocks(1) == 4, "block conservation on unequal pair");
    check(vm.cards[n].cache[0].blocks.size() <= vm.cards[w].cache[0].blocks.size(),
          "narrower rank never maps more blocks than wider rank");
  }
}
}  // namespace

int main() {
  refill_across_blocks();
  unequal_ranks_map_only_needed_blocks();
  using engine::shared::KvShareVm;
  using engine::shared::VmRegion;
  constexpr uint64_t kBlk = 2ull << 20;  // 2 MiB
  constexpr uint32_t kLayers = 2, kExperts = 8, kCap = 128;

  KvShareVm<uint64_t> vm;
  vm.blk = kBlk;
  vm.banks = {kLayers, kExperts};
  vm.slot_bytes = {1ull << 20, 1ull << 20};  // 2 experts per 2 MiB block
  // 2 KV regions, 1 MiB per page (div 1): fixed backs 2 pages (2 MiB = 1 block), dynamic holds up to 126 more.
  vm.kv_specs = {{1ull << 20, 1, kCap}, {1ull << 20, 1, kCap}};
  vm.cards.resize(2);
  uint64_t next_h = 1;
  for (size_t c = 0; c < 2; ++c) {
    auto &cr = vm.cards[c];
    for (size_t x = 0; x < 2; ++x) {
      VmRegion<uint64_t> r;
      r.va = reinterpret_cast<uint8_t *>(0x10000000ull + (c * 0x1000000ull) + (x * 0x100000ull));
      r.fixed = 2 * kBlk;  // 4 pages fixed
      cr.kv.push_back(r);
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
      VmRegion<uint64_t> r;
      r.va = reinterpret_cast<uint8_t *>(0x20000000ull + (c * 0x1000000ull) + (l * 0x100000ull));
      r.fixed = kBlk;  // 2 floor experts fixed
      cr.cache.push_back(r);
    }
    for (int i = 0; i < 6; ++i) cr.spare.push_back(next_h++);
  }
  const size_t total0 = vm.total_blocks(0);
  check(total0 == 6 && vm.total_blocks(1) == 6, "initial block conservation");
  check(vm.own_pages() == 4, "fixed KV pages backed");

  // 1. Grow KV to 6 pages (needs 2 blocks per region = 4 blocks total).
  check(vm.grow_kv(6), "grow_kv moved blocks");
  check(vm.own_pages() == 6 && vm.spare_blocks() == 4, "KV grew to 6 pages");
  check(vm.total_blocks(0) == total0 && vm.total_blocks(1) == total0, "block conservation after grow");

  // 2. Shrink KV back to 4 pages -> 4 blocks return to spare (total 6 spare).
  check(vm.shrink_kv(4), "shrink_kv returned blocks");
  check(vm.own_pages() == 4 && vm.spare_blocks() == 6, "KV shrunk back to 4");

  // 3. Refill caches using spare blocks.
  std::vector<int32_t> s0 = {0, 1, -1, -1, -1, -1, -1, -1};
  std::vector<int32_t> s1 = {0, 1, -1, -1, -1, -1, -1, -1};
  std::vector<uint32_t> u0 = {2, 3, 4, 5}, u1 = {2, 3, 4, 5};
  std::vector<std::span<const int32_t>> slots = {s0, s1};
  std::vector<std::span<const uint32_t>> uncached = {u0, u1};
  std::vector<float> use = {
      10, 10, 9, 8, 1, 1, 0, 0,
      10, 10, 7, 6, 5, 4, 0, 0,
  };
  const auto refills = vm.plan_refills(use, slots, uncached, 6);
  check(!refills.empty(), "refills planned from spare");
  for (const auto &rf : refills) {
    vm.map_cache_for_slot(rf.layer, rf.slot);
    (rf.layer == 0 ? s0 : s1)[rf.expert] = rf.slot;
  }
  check(vm.total_blocks(0) == total0 && vm.total_blocks(1) == total0, "block conservation after refill");

  // 4. Reclaim KV for 8 pages (needs 4 blocks across 2 regions > spare after refill).
  const auto evicts = vm.plan_evict_for_kv(8, use, slots);
  check(!evicts.empty(), "evictions planned to grow KV");
  vm.commit_evict_unmap(evicts, 8);
  check(vm.own_pages() == 8, "KV reclaimed to 8 pages");
  check(vm.total_blocks(0) == total0 && vm.total_blocks(1) == total0, "block conservation after evict+grow");

  // Apply ops cleanly.
  vm.remapper.run(8, 0, false, [](const auto &) {});
  check(vm.remapper.empty() && vm.remapper.kv_mapped() == 8, "remapper flushed");

  std::printf("kv_share_vm_test: ok\n");
  return 0;
}
