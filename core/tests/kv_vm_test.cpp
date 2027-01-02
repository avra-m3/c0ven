// Host tests for shared 2 MiB VM block accounting and background remapper (core/models/shared/kv_vm.h).
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#include "models/shared/kv_vm.h"

using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F>
void throws_any(F f, const char *why) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(why);
}

}  // namespace

int main() {
  // 1. Page and slot accounting at 2 MiB block granularity (pure arithmetic).
  constexpr uint64_t blk2m = 2ull << 20;
  check(vm_region_pages(blk2m, blk2m, 1ull << 20, 2, 100, 1) == 8, "4 MiB / 1 MiB * 2 = 8 pages");
  check(vm_region_blocks(blk2m, blk2m, 1ull << 20, 2, 8) == 1, "8 pages needs 1 dynamic block past 2 MiB fixed");
  check(vm_region_blocks(blk2m, blk2m, 1ull << 20, 2, 4) == 0, "4 pages fits in 2 MiB fixed");
  check(vm_cache_slots(blk2m, blk2m, 512ull << 10, 64, 2) == 12, "6 MiB / 512 KiB = 12 slots");

  // 2. Growing and shrinking a VmRegion over a real byte array (small block size for valid pointer arithmetic).
  constexpr uint64_t blk = 64;
  std::array<uint8_t, 5 * blk> backing{};
  VmRegion<uint32_t> reg;
  reg.va = backing.data();
  reg.fixed = blk;
  std::vector<uint32_t> spare = {10, 20, 30};
  std::vector<VmOp<uint32_t>> ops;

  check(vm_resize_region(reg, spare, blk, 2, ops, "grow"), "grow moved blocks");
  check(reg.blocks == std::vector<uint32_t>({30, 20}) && spare == std::vector<uint32_t>({10}), "LIFO spare pop");
  check(ops.size() == 2 && ops[0].block == 30 && ops[1].block == 20, "queued map ops");
  check(ops[0].va == reg.va + blk && ops[1].va == reg.va + 2 * blk, "op addresses");

  // Strong guarantee: requesting more blocks than spare leaves region, spare and ops untouched.
  ops.clear();
  throws_any([&] { vm_resize_region(reg, spare, blk, 4, ops, "grow_fail"); }, "insufficient spare threw");
  check(reg.blocks == std::vector<uint32_t>({30, 20}) && spare == std::vector<uint32_t>({10}) && ops.empty(),
        "failed resize left inputs intact");

  check(vm_resize_region(reg, spare, blk, 1, ops, "shrink"), "shrink moved block");
  check(reg.blocks == std::vector<uint32_t>({30}) && spare == std::vector<uint32_t>({10, 20}), "returned to spare");
  check(ops.size() == 1 && ops[0].block == 0 && ops[0].va == reg.va + 2 * blk, "queued unmap op");

  // 3. VmRemapper synchronous, background, failed growth, empty error message, reap and reset.
  VmRemapper<uint32_t> remapper;
  remapper.queue({reg.va + blk, 30});
  std::vector<uint32_t> applied;
  remapper.run(4, 2, false, [&](const VmOp<uint32_t> &op) { applied.push_back(op.block); });
  check(applied == std::vector<uint32_t>({30}) && remapper.kv_mapped() == 4 && remapper.ring_mapped() == 2,
        "sync remap");

  remapper.queue({reg.va + 2 * blk, 20});
  size_t bg_count = 0;
  remapper.run(
      8, 4, true, [&](const VmOp<uint32_t> &op) { applied.push_back(op.block); },
      [&](size_t n, double) { bg_count = n; });
  remapper.finish();
  check(applied == std::vector<uint32_t>({30, 20}) && bg_count == 1 && remapper.kv_mapped() == 8 &&
            remapper.ring_mapped() == 4,
        "background remap");

  // Failed background growth must NOT publish target counts, and poisons remapper until reset().
  remapper.queue({reg.va + 3 * blk, 10});
  remapper.run(16, 8, true, [](const VmOp<uint32_t> &) { throw std::runtime_error("mock vm fault"); });
  throws_any([&] { remapper.finish(); }, "bg growth fault propagated");
  check(remapper.failed() && remapper.kv_mapped() == 8 && remapper.ring_mapped() == 4,
        "failed growth did not publish target counts");
  throws_any([&] { remapper.run(16, 8, false, [](const VmOp<uint32_t> &) {}); },
             "poisoned remapper refuses subsequent empty run");
  check(remapper.kv_mapped() == 8 && remapper.ring_mapped() == 4, "poisoned run kept conservative counts");

  // Empty-message exception must still be treated as failure (exception_ptr, not string emptiness).
  remapper.reset(4, 2);
  remapper.queue({reg.va + 2 * blk, 20});
  remapper.run(8, 4, true, [](const VmOp<uint32_t> &) { throw std::runtime_error(""); });
  throws_any([&] { remapper.finish(); }, "empty-message exception propagated");
  check(remapper.failed() && remapper.kv_mapped() == 4 && remapper.ring_mapped() == 2,
        "empty-message fault kept conservative counts");

  // Synchronous failure also poisons without publishing.
  remapper.reset(4, 2);
  remapper.queue({reg.va + 2 * blk, 20});
  throws_any([&] { remapper.run(8, 4, false, [](const VmOp<uint32_t> &) { throw std::runtime_error("sync fault"); }); },
             "sync fault propagated");
  check(remapper.failed() && remapper.kv_mapped() == 4 && remapper.ring_mapped() == 2,
        "sync fault kept conservative counts");

  // Shrinking drops mapped level immediately; reap() propagates failure when background thread finishes.
  remapper.reset(16, 8);
  remapper.queue({reg.va + 2 * blk, 0});
  remapper.run(12, 6, true, [](const VmOp<uint32_t> &) { throw std::runtime_error("reap fault"); });
  check(remapper.kv_mapped() == 12 && remapper.ring_mapped() == 6, "shrink drops mapped immediately");
  bool reaped_err = false;
  for (int i = 0; i < 1000 && !reaped_err; i++) {
    try {
      remapper.reap();
    } catch (const std::runtime_error &) {
      reaped_err = true;
    }
    if (!reaped_err) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  check(reaped_err && remapper.failed(), "reap propagated background error");

  std::printf("kv_vm_test: ok\n");
  return 0;
}
