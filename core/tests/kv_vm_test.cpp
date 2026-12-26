// Host tests for shared 2 MiB VM block accounting and background remapper (core/models/shared/kv_vm.h).
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "models/shared/kv_vm.h"

using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

}  // namespace

int main() {
  constexpr uint64_t blk = 2ull << 20;  // 2 MiB
  // 1. Page and slot accounting.
  check(vm_region_pages(blk, blk, 1ull << 20, 2, 100, 1) == 8, "4 MiB / 1 MiB * 2 = 8 pages");
  check(vm_region_blocks(blk, blk, 1ull << 20, 2, 8) == 1, "8 pages needs 1 dynamic block past 2 MiB fixed");
  check(vm_region_blocks(blk, blk, 1ull << 20, 2, 4) == 0, "4 pages fits in 2 MiB fixed");
  check(vm_cache_slots(blk, blk, 512ull << 10, 64, 2) == 12, "6 MiB / 512 KiB = 12 slots");

  // 2. Growing and shrinking a VmRegion moves handles between region and spare pool.
  VmRegion<uint32_t> reg;
  reg.va = reinterpret_cast<uint8_t *>(0x10000000ULL);
  reg.fixed = blk;
  std::vector<uint32_t> spare = {10, 20, 30};
  std::vector<VmOp<uint32_t>> ops;

  check(vm_resize_region(reg, spare, blk, 2, ops, "grow"), "grow moved blocks");
  check(reg.blocks == std::vector<uint32_t>({30, 20}) && spare == std::vector<uint32_t>({10}), "LIFO spare pop");
  check(ops.size() == 2 && ops[0].block == 30 && ops[1].block == 20, "queued map ops");
  check(ops[0].va == reg.va + blk && ops[1].va == reg.va + 2 * blk, "op addresses");

  ops.clear();
  check(vm_resize_region(reg, spare, blk, 1, ops, "shrink"), "shrink moved block");
  check(reg.blocks == std::vector<uint32_t>({30}) && spare == std::vector<uint32_t>({10, 20}), "returned to spare");
  check(ops.size() == 1 && ops[0].block == 0 && ops[0].va == reg.va + 2 * blk, "queued unmap op");

  // 3. VmRemapper synchronous and background execution + error propagation.
  VmRemapper<uint32_t> remapper;
  remapper.ops().push_back({reg.va + blk, 30});
  std::vector<uint32_t> applied;
  remapper.run(16, 8, false, [&](const VmOp<uint32_t> &op) { applied.push_back(op.block); });
  check(applied == std::vector<uint32_t>({30}) && remapper.kv_mapped() == 16 && remapper.ring_mapped() == 8,
        "sync remap");

  remapper.ops().push_back({reg.va + 2 * blk, 20});
  size_t bg_count = 0;
  remapper.run(
      24, 12, true, [&](const VmOp<uint32_t> &op) { applied.push_back(op.block); },
      [&](size_t n, double) { bg_count = n; });
  remapper.finish();
  check(applied == std::vector<uint32_t>({30, 20}) && bg_count == 1 && remapper.kv_mapped() == 24 &&
            remapper.ring_mapped() == 12,
        "background remap");

  // Shrinking drops mapped level immediately before background unmap finishes.
  remapper.ops().push_back({reg.va + 2 * blk, 0});
  remapper.run(12, 6, true, [](const VmOp<uint32_t> &) { throw std::runtime_error("mock vm fault"); });
  check(remapper.kv_mapped() == 12 && remapper.ring_mapped() == 6, "shrink drops mapped immediately");
  bool threw = false;
  try {
    remapper.finish();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  check(threw, "background remap error propagated");

  std::printf("kv_vm_test: ok\n");
  return 0;
}
