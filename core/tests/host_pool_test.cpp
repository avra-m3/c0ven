// CPU unit tests for engine::HostPool and engine::HostSlab (core/util/host_pool.{h,cpp}).
#include "util/host_pool.h"

#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

#include "test_util.h"

using namespace engine;

namespace {

struct FakeAllocator {
  struct Block {
    std::vector<uint8_t> storage;
    int flags = 0;
  };
  std::map<uint8_t *, Block> blocks;
  size_t map_calls = 0;
  size_t unmap_calls = 0;
  bool fail_hugetlb = false;

  HostPool::Hooks hooks(size_t page_size) {
    return HostPool::Hooks{
        .huge_page_size = page_size,
        .map = [this](void *addr, size_t len, int /*prot*/, int flags) -> void * {
          ++map_calls;
          if (fail_hugetlb && (flags & MAP_HUGETLB)) {
            errno = ENOMEM;
            return MAP_FAILED;
          }
          if (addr != nullptr && (flags & MAP_FIXED)) return addr;
          auto buf = std::vector<uint8_t>(len, 0);
          uint8_t *p = buf.data();
          blocks.emplace(p, Block{std::move(buf), flags});
          return p;
        },
        .unmap = [this](void *addr, size_t /*len*/) -> int {
          ++unmap_calls;
          blocks.erase(static_cast<uint8_t *>(addr));
          return 0;
        },
    };
  }
};

void test_slab_rounding_and_carve(size_t page_size) {
  FakeAllocator fake;
  {
    HostPool pool(fake.hooks(page_size));
    EXPECT(pool.huge_page_size() == page_size, "page size mismatch");

    const size_t payload = page_size + 4096;
    const size_t expected_mapped = 2 * page_size;
    HostSlab *kv = pool.alloc_slab(HostPoolTag::kv, payload, expected_mapped);
    EXPECT(kv != nullptr, "expected kv slab to allocate");
    EXPECT(kv->mapped_bytes() == expected_mapped, "mapped %zu != %zu", kv->mapped_bytes(), expected_mapped);
    EXPECT(kv->payload_bytes() == payload, "payload mismatch");
    EXPECT(pool.payload_bytes(HostPoolTag::kv) == payload, "pool payload mismatch");
    EXPECT(pool.mapped_bytes(HostPoolTag::kv) == expected_mapped, "pool mapped mismatch");
    EXPECT(pool.total_mapped_bytes() == expected_mapped, "total mapped mismatch");

    uint8_t *p0 = kv->carve(100, 256);
    uint8_t *p1 = kv->carve(64, 512);
    EXPECT(p0 == kv->base(), "first carve should start at base");
    EXPECT((p1 - kv->base()) == 512, "second carve should align to 512");
    EXPECT(kv->used_bytes() == 576, "used_bytes %zu != 576", kv->used_bytes());

    EXPECT(pool.contains(kv->base()), "contains base");
    EXPECT(pool.contains(kv->base() + payload - 1), "contains payload end");
    EXPECT(pool.contains(kv->base() + expected_mapped - 1), "contains mapped end");
    EXPECT(!pool.contains(kv->base() - 1), "contains before base");
    EXPECT(!pool.contains(kv->base() + expected_mapped), "contains past end");
    EXPECT(!pool.contains(nullptr), "contains nullptr");

    const size_t before_throw = kv->used_bytes();
    bool threw = false;
    try {
      kv->carve(payload, 256);
    } catch (const std::logic_error &) {
      threw = true;
    }
    EXPECT(threw, "overflow carve must throw std::logic_error");
    EXPECT(kv->used_bytes() == before_throw, "overflow carve mutated used_bytes");

    pool.release_slab(HostPoolTag::kv);
    EXPECT(pool.slab(HostPoolTag::kv) == nullptr, "released slab should be null");
    EXPECT(pool.payload_bytes(HostPoolTag::kv) == 0, "released payload should be 0");
    EXPECT(pool.total_mapped_bytes() == 0, "released total mapped should be 0");
    EXPECT(!pool.contains(p0), "released pointer must no longer be contained");

    HostSlab *reacquired = pool.alloc_slab(HostPoolTag::checkpoints, 8192, page_size);
    EXPECT(reacquired != nullptr, "reacquire after release should succeed");
    EXPECT(pool.mapped_bytes(HostPoolTag::checkpoints) == page_size, "reacquired mapped mismatch");
  }
  EXPECT(fake.blocks.empty(), "destructor must unmap all slabs");
}

void test_budget_and_fallback() {
  FakeAllocator fake;
  constexpr size_t k2M = 2ull << 20;
  HostPool pool(fake.hooks(k2M));

  // Payload rounds up to 2 pages (4 MiB), budget is only 2 MiB -> refused without calling map().
  HostSlab *short_budget = pool.alloc_slab(HostPoolTag::kv, k2M + 1, k2M);
  EXPECT(short_budget == nullptr, "budget shortfall should return nullptr");
  EXPECT(fake.map_calls == 0, "budget shortfall must not call mmap");

  // MAP_HUGETLB failure returns nullptr cleanly and falls back without corrupting state.
  fake.fail_hugetlb = true;
  EXPECT(pool.alloc_slab(HostPoolTag::checkpoints, 4096, k2M) == nullptr, "mmap failure returns nullptr");
  EXPECT(pool.total_mapped_bytes() == 0, "failed map must leave total_mapped_bytes at 0");

  // Arena fallback returns nullptr cleanly and triggers on-fail fallback message once.
  EXPECT(pool.alloc_arena_piece(1ull << 30, 0) == nullptr, "failed arena piece returns nullptr");
  EXPECT(pool.alloc_arena_piece(1ull << 30, 1) == nullptr, "second failed arena piece returns nullptr");
  EXPECT(pool.mapped_bytes(HostPoolTag::arena) == 0, "failed arena piece adds no mapped bytes");
}

void test_multi_tag_accounting() {
  FakeAllocator fake;
  constexpr size_t k1G = 1ull << 30;
  HostPool pool(fake.hooks(k1G));

  void *arena0 = pool.alloc_arena_piece(k1G, 0);
  EXPECT(arena0 != nullptr, "arena piece should succeed");
  uint8_t *ngram_cache = pool.map_ngram_cache(k1G);
  EXPECT(ngram_cache != nullptr, "ngram cache should succeed");
  HostSlab *kv = pool.alloc_slab(HostPoolTag::kv, 512ull << 20, k1G);
  HostSlab *ckpt = pool.alloc_slab(HostPoolTag::checkpoints, 256ull << 20, k1G);
  EXPECT(kv != nullptr && ckpt != nullptr, "kv and ckpt slabs should succeed");

  EXPECT(pool.mapped_bytes(HostPoolTag::arena) == k1G, "arena mapped mismatch");
  EXPECT(pool.mapped_bytes(HostPoolTag::ngram) == k1G, "ngram mapped mismatch");
  EXPECT(pool.mapped_bytes(HostPoolTag::kv) == k1G, "kv mapped mismatch");
  EXPECT(pool.mapped_bytes(HostPoolTag::checkpoints) == k1G, "ckpt mapped mismatch");
  EXPECT(pool.total_mapped_bytes() == 4 * k1G, "total mapped mismatch");
  EXPECT(pool.contains(arena0) && pool.contains(ngram_cache) && pool.contains(kv->base()) && pool.contains(ckpt->base()),
         "pool should contain all active tags");

  pool.release_ngram();
  EXPECT(pool.mapped_bytes(HostPoolTag::ngram) == 0, "released ngram mapped should be 0");
  EXPECT(pool.total_mapped_bytes() == 3 * k1G, "total mapped after ngram release");
}

}  // namespace

int main() {
  test_slab_rounding_and_carve(2ull << 20);
  test_slab_rounding_and_carve(1ull << 30);
  test_budget_and_fallback();
  test_multi_tag_accounting();
  std::printf("PASS: host_pool_test\n");
  return 0;
}
