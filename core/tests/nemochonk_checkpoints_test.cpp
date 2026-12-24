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
  bool fail = true;
  HostPool::Hooks hooks{
      .huge_page_size = page,
      .map = [&](void *, size_t n, int prot, int) {
        return fail ? MAP_FAILED : mmap(nullptr, n, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      },
      .unmap = [](void *p, size_t n) { return munmap(p, n); }};
  HostPool pool(hooks);
  nemochonk::Checkpoints cp{pool, page, 0};
  LoadInfo info;
  std::vector<uint8_t *> ptrs;
  Pinned rt;
  cp.allocate(rt, info, 0, bytes, ptrs);
  EXPECT(ptrs.empty() && !rt.allocations, "empty checkpoint pool");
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
  EXPECT(rt.allocations == 2 && !info.checkpoint_huge_bytes, "ordinary fallback");
  cp.release(rt, info, ptrs);
  EXPECT(rt.released == 2 && ptrs.empty(), "release fallback");
  fail = false;
  cp.fallback = 0;
  cp.allocate(rt, info, 2, bytes, ptrs);
  EXPECT(ptrs.size() == 2 && ptrs[1] - ptrs[0] == 512 && cp.pool.contains(ptrs[1]), "slot alignment");
  EXPECT(cp.bounce && rt.allocations == 3, "expected one pinned staging buffer");
  EXPECT(info.checkpoint_huge_bytes == 1024 && pool.total_mapped_bytes() == page, "checkpoint accounting");
  cp.release(rt, info, ptrs);
  EXPECT(!cp.bounce && rt.released == 3 && !info.checkpoint_huge_bytes && !pool.total_mapped_bytes(),
         "release checkpoint slab");
  cp.budget = 0;
  cp.allocate(rt, info, 1, bytes, ptrs);
  EXPECT(rt.allocations == 4, "pinned checkpoints without a huge-page request");
  cp.release(rt, info, ptrs);
  for (auto budget : {size_t(0), page}) {
    cp.budget = budget;
    rt.limit = rt.allocations + (budget ? 0 : 1);
    try {
      cp.allocate(rt, info, 2, bytes, ptrs);
      EXPECT(false, "expected pinning failure");
    } catch (const std::bad_alloc &) {
      EXPECT(rt.released == rt.allocations && ptrs.empty() && !pool.total_mapped_bytes(), "failed allocation leaked");
    }
  }
}
