#include <sys/mman.h>

#include "models/nemochonk/checkpoints.h"
#include "test_util.h"

namespace {
struct Pinned {
  unsigned allocations = 0, released = 0;
  unsigned limit = UINT32_MAX;
  void *alloc_host(size_t bytes) {
    if (allocations == limit) throw std::bad_alloc();
    ++allocations;
    return new uint8_t[bytes];
  }
  void free(void *p) {
    ++released;
    delete[] static_cast<uint8_t *>(p);
  }
};
}  // namespace

int main() {
  using namespace engine;
  constexpr size_t page = 4096, bytes = 257;
  bool fail = false;
  HostPool::Hooks hooks{
      .huge_page_size = page,
      .map = [&](void *, size_t n, int prot, int) {
        return fail ? MAP_FAILED : mmap(nullptr, n, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      },
      .unmap = [](void *p, size_t n) { return munmap(p, n); }};
  HostPool pool(hooks);
  EXPECT(pool.alloc_arena_piece(page, 0), "missing arena piece");
  fail = true;
  nemochonk::Checkpoints cp{pool, page, 0};
  LoadInfo info;
  std::vector<uint8_t *> ptrs;
  Pinned rt;
  cp.allocate(rt, info, 0, bytes, ptrs);
  EXPECT(ptrs.empty() && !rt.allocations && info.huge_pages_mapped_bytes == page, "empty checkpoint pool");
  try {
    cp.allocate(rt, info, 2, bytes, ptrs);
    EXPECT(false, "zero fallback allowed %u pinned allocations", rt.allocations);
  } catch (const std::runtime_error &e) {
    EXPECT(std::string(e.what()).find("checkpoints: huge-page fallback") != std::string::npos, "%s", e.what());
  }
  EXPECT(rt.allocations == 0, "checked fallback after pinning");
  cp.fallback = 1023;
  try {
    cp.allocate(rt, info, 2, bytes, ptrs);
    EXPECT(false, "ignored slot alignment in fallback check");
  } catch (const std::runtime_error &) {
  }
  cp.fallback = 1024;
  cp.allocate(rt, info, 2, bytes, ptrs);
  EXPECT(rt.allocations == 2 && !info.checkpoint_huge_bytes && info.huge_pages_mapped_bytes == page,
         "ordinary fallback");
  cp.release(rt, info, ptrs);
  EXPECT(rt.released == 2 && ptrs.empty(), "release fallback");
  fail = false;
  cp.fallback = 0;
  cp.allocate(rt, info, 2, bytes, ptrs);
  EXPECT(ptrs.size() == 2 && ptrs[1] - ptrs[0] == 512 && cp.pool.contains(ptrs[1]), "slot alignment");
  EXPECT(cp.bounce && rt.allocations == 3, "expected one pinned staging buffer");
  EXPECT(info.checkpoint_huge_bytes == 1024 && info.huge_pages_mapped_bytes == 2 * page &&
             pool.total_mapped_bytes() == 2 * page, "checkpoint accounting");
  cp.release(rt, info, ptrs);
  EXPECT(!cp.bounce && rt.released == 3 && !info.checkpoint_huge_bytes && info.huge_pages_mapped_bytes == page &&
             pool.total_mapped_bytes() == page,
         "release checkpoint slab");
  cp.budget = 0;
  cp.allocate(rt, info, 1, bytes, ptrs);
  EXPECT(rt.allocations == 4, "pinned checkpoints without a huge-page request");
  // Double-allocate must be refused without changing published pointers.
  bool double_alloc = false;
  try {
    cp.allocate(rt, info, 1, bytes, ptrs);
  } catch (const std::logic_error &) {
    double_alloc = true;
  }
  EXPECT(double_alloc, "double allocate refused");
  cp.release(rt, info, ptrs);
  // Repeated release is a safe no-op.
  cp.release(rt, info, ptrs);
  for (auto budget : {size_t(0), page}) {
    cp.budget = budget;
    rt.limit = rt.allocations + (budget ? 0 : 1);
    try {
      cp.allocate(rt, info, 2, bytes, ptrs);
      EXPECT(false, "expected pinning failure");
    } catch (const std::bad_alloc &) {
      EXPECT(rt.released == rt.allocations && ptrs.empty() && !info.checkpoint_huge_bytes &&
                 info.huge_pages_mapped_bytes == page && pool.total_mapped_bytes() == page, "failed allocation leaked");
    }
  }
  // Direct CheckpointSlab: bounce_need_fn is NOT called for pinned fallback, only for HugeTLB slabs.
  {
    shared::CheckpointSlab slab;
    unsigned bounce_calls = 0;
    rt.limit = UINT32_MAX;
    slab.allocate(rt, &pool, 0, 0, info, 1, 256, ptrs, [&] {
      ++bounce_calls;
      return uint64_t{64};
    });
    EXPECT(bounce_calls == 0 && !slab.bounce() && slab.allocated(), "pinned fallback skips bounce_need_fn");
    slab.release(rt, &pool, info, ptrs);
    slab.allocate(rt, &pool, page, 0, info, 1, 256, ptrs, [&] {
      ++bounce_calls;
      return uint64_t{64};
    });
    EXPECT(bounce_calls == 1 && slab.bounce() && slab.bounce_bytes() == 64, "hugetlb uses smaller bounce buffer");
    slab.release(rt, &pool, info, ptrs);
    EXPECT(!slab.allocated() && !slab.bounce(), "released slab clears bounce");
  }
  // PageTableLayout validation: bounds, parity, zero-length writes and zero page_classes.
  {
    const shared::PageTableLayout layout{2, 8, 16, 2};
    const uint32_t valid[] = {2, 5, 6};
    shared::validate_page_table_write(layout, 0, 0, valid);
    shared::validate_page_table_write(layout, 1, 8, {});
    auto expect_err = [](auto fn, const char *why) {
      bool threw = false;
      try {
        fn();
      } catch (const std::exception &) {
        threw = true;
      }
      EXPECT(threw, "%s", why);
    };
    const uint32_t bad_parity[] = {3, 4};
    expect_err([&] { shared::validate_page_table_write(layout, 0, 0, bad_parity); }, "parity mismatch");
    const uint32_t oob_page[] = {16};
    expect_err([&] { shared::validate_page_table_write(layout, 0, 0, oob_page); }, "page >= kv_pages");
    expect_err([&] { shared::validate_page_table_write(layout, 2, 0, {}); }, "slot >= slots");
    expect_err([&] { shared::validate_page_table_write(layout, 0, 7, valid); }, "write past pages_per_slot");
    expect_err([&] { shared::validate_page_table_write({2, 8, 16, 0}, 0, 0, {}); }, "page_classes == 0");
  }
}
