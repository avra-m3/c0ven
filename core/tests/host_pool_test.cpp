// CPU unit tests for engine::HostPool and engine::HostSlab (core/util/host_pool.{h,cpp}).
#include "util/host_pool.h"
#include "cpu/arena.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>

#include "test_util.h"

using namespace engine;

namespace {

struct FakeAllocator {
  size_t map_calls = 0;
  size_t unmap_calls = 0;
  size_t reserved = 0;
  size_t released = 0;
  bool fail_hugetlb = false;
  bool fail_tail = false;

  HostPool::Hooks hooks(size_t page_size) {
    return HostPool::Hooks{
        .huge_page_size = page_size,
        .map = [this](void *addr, size_t len, int /*prot*/, int flags) -> void * {
          ++map_calls;
          if ((fail_hugetlb && (flags & MAP_HUGETLB)) ||
              (fail_tail && (flags & MAP_FIXED) && !(flags & MAP_HUGETLB))) {
            errno = ENOMEM;
            return MAP_FAILED;
          }
          if (!(flags & MAP_FIXED)) reserved += len;
          // Exercise real address ranges without committing gigabytes in the CPU suite.
          return mmap(addr, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | (flags & MAP_FIXED), -1, 0);
        },
        .unmap = [this](void *addr, size_t len) -> int {
          ++unmap_calls;
          released += len;
          const int rc = munmap(addr, len);
          EXPECT(rc == 0, "unmap failed");
          return rc;
        },
    };
  }
};

void test_borrowed_piece() {
  constexpr size_t page = 2 << 20;
  FakeAllocator fake;
  {
    HostPool kept(fake.hooks(page));
    cpu::Arena output(page, cpu::Arena::Policy::ordinary, 0, &kept);
    {
      HostPool original(fake.hooks(page));
      cpu::Arena input(page, cpu::Arena::Policy::ordinary, page, &original);
      auto *at = input.allocate(page);
      {
        HostPool scratch(fake.hooks(page));
        cpu::Arena aborted(page, cpu::Arena::Policy::ordinary, 0, &scratch);
        (void)aborted.borrow(input, 0);
        EXPECT(aborted.allocate(page) == at, "new mapping for a borrowed piece");
      }
      EXPECT(fake.unmap_calls == 0, "aborted loan unmapped live bytes");
      output.borrow(input, 0)();
      EXPECT(output.allocate(page) == at, "committed loan changed the address");
    }
    EXPECT(!fake.unmap_calls && kept.mapped_bytes(HostPoolTag::arena) == page, "caller lost the adopted piece");
  }
  EXPECT(fake.map_calls == 1 && fake.unmap_calls == 1, "shared piece lifetime");
}

void test_kv_cache_line_packing() {
  FakeAllocator fake;
  constexpr size_t page = 2 << 20;
  HostPool pool(fake.hooks(page));
  // Two ranks, ten attention layers, 8,722 four-cell pages per K or V buffer.
  constexpr size_t buffer = 8722 * 1088;
  HostSlab *kv = pool.alloc_slab(HostPoolTag::kv, 40 * buffer, 181 * page);
  EXPECT(kv != nullptr, "KV needs exactly 181 huge pages");
  for (size_t i = 0; i < 40; ++i)
    EXPECT(kv->carve(buffer, 64) == kv->base() + i * buffer, "unexpected KV padding");
}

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
    EXPECT(!pool.contains(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(kv->base()) - 1)), "contains before base");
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
  EXPECT(fake.map_calls == fake.unmap_calls, "destructor must unmap all slabs");
}

void test_padding() {
  FakeAllocator fake;
  constexpr size_t page = 2 << 20;
  HostPool pool(fake.hooks(page));
  const auto kv = HostPoolTag::kv, table = HostPoolTag::ngram;
  EXPECT(!pool.claim_padding(kv, 1), "no slab");
  auto *slab = pool.alloc_slab(kv, page - 127, page);
  EXPECT(slab && !pool.claim_padding(kv, 65), "alignment leaves only one cache line");
  EXPECT(pool.claim_padding(kv, 64) == slab->base() + page - 64, "exact fit");
  EXPECT(!pool.claim_padding(kv, 1), "no second claim");
  EXPECT(slab->carve(page - 127) == slab->base(), "padding must not consume KV");
  EXPECT(pool.payload_bytes(kv) == page - 127 && pool.mapped_bytes(kv) == page, "KV accounting");
  EXPECT(pool.map_ngram_ram(page + 4096, page) != nullptr, "partial table");
  EXPECT(!pool.claim_padding(table, 1), "no padding in the ordinary tail");
  pool.release_ngram();
  auto *base = pool.map_ngram_ram(page - 4096, page);
  EXPECT(base && pool.claim_padding(table, 4096) == base + page - 4096, "cache after the table");
  EXPECT(pool.total_mapped_bytes() == 2 * page, "no extra pages");
}

void test_failed_ngram_tail() {
  constexpr size_t huge = 2 << 20;
  const size_t ordinary = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  FakeAllocator fake{.fail_tail = true};
  HostPool pool(fake.hooks(huge));
  bool threw = false;
  try {
    pool.map_ngram_ram(huge + ordinary, huge);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  EXPECT(threw && fake.map_calls == 3, "the failed ordinary tail map must throw");
  EXPECT(fake.released == fake.reserved, "returned %zu of %zu bytes reserved for the table", fake.released,
         fake.reserved);
  EXPECT(pool.mapped_bytes(HostPoolTag::ngram) == 0, "a failed table map must not leave a pool entry");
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

void test_fallback_limit() {
  HostPool pool;
  auto refused = [&](HostPoolTag tag, uint64_t bytes, uint64_t limit) {
    try {
      pool.check_fallback(tag, bytes, limit);
      return false;
    } catch (const std::runtime_error &) {
      return true;
    }
  };
  EXPECT(refused(HostPoolTag::kv, 1, 0), "zero headroom must forbid fallback");
  EXPECT(refused(HostPoolTag::checkpoints, 101, 100), "checkpoint pool alone exceeds the limit");
  pool.check_fallback(HostPoolTag::kv, 60, 100);
  EXPECT(refused(HostPoolTag::checkpoints, 41, 100), "checkpoint pool must account for pinned KV");
  for (int wake = 0; wake < 2; wake++) pool.check_fallback(HostPoolTag::checkpoints, 40, 100);
}

void test_lookup_during_arena_growth() {
  FakeAllocator fake;
  HostPool pool(fake.hooks(4096));
  const auto *checkpoint = pool.alloc_slab(HostPoolTag::checkpoints, 4096, 4096);
  EXPECT(checkpoint, "checkpoint allocation failed");
  std::jthread swaps([&] {
    for (size_t i = 0; i < 256; i++) EXPECT(pool.alloc_arena_piece(4096, i), "arena growth failed");
  });
  for (int i = 0; i < 4096; i++) {
    EXPECT(pool.contains(checkpoint->base()), "lost checkpoint during arena growth");
    if (i % 64 == 0) {
      EXPECT(pool.alloc_slab(HostPoolTag::kv, 4096, 4096), "KV slab allocation failed");
      pool.release_slab(HostPoolTag::kv);
    }
  }
  try {
    pool.alloc_slab(HostPoolTag::kv, SIZE_MAX, SIZE_MAX);
    EXPECT(false, "accepted overflowing slab size");
  } catch (const std::overflow_error &) {
  }
}

void test_budgeted_arena() {
  constexpr size_t page = 2 << 20;
  for (unsigned budget : {0, 1, 2}) {
    FakeAllocator fake;
    {
      HostPool pool(fake.hooks(page));
      {
        cpu::Arena arena(page, cpu::Arena::Policy::ordinary, budget * page, &pool);
        auto *first = arena.allocate(page);
        EXPECT(pool.contains(first) == bool(budget), "wrong arena backing with budget %u", budget);
        fake.fail_hugetlb = true;
        EXPECT(!pool.contains(arena.allocate(page)), "fallback billed to the pool");
        EXPECT(fake.map_calls == budget, "arena exceeded budget or skipped a mapping");
        const auto expected = budget ? page : 0;
        EXPECT(pool.mapped_bytes(HostPoolTag::arena) == expected && pool.total_mapped_bytes() == expected,
               "wrong arena accounting");
      }
      EXPECT(!fake.unmap_calls, "only the pool releases the mapping");
    }
    EXPECT(fake.unmap_calls == unsigned(budget != 0), "missing or duplicate unmap");
  }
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

  EXPECT(!pool.alloc_slab(HostPoolTag::vision, k1G, 0), "vision needs spare pages");
  auto *vision = pool.alloc_slab(HostPoolTag::vision, k1G / 2, k1G);
  EXPECT(vision && pool.total_mapped_bytes() == 5 * k1G, "vision should take one page");
  pool.release_slab(HostPoolTag::vision);
  pool.release_ngram();
  EXPECT(pool.mapped_bytes(HostPoolTag::ngram) == 0, "released ngram mapped should be 0");
  EXPECT(pool.total_mapped_bytes() == 3 * k1G, "total mapped after ngram release");
}

}  // namespace

int main() {
  test_borrowed_piece();
  test_kv_cache_line_packing();
  test_padding();
  test_failed_ngram_tail();
  test_slab_rounding_and_carve(2ull << 20);
  test_slab_rounding_and_carve(1ull << 30);
  test_budget_and_fallback();
  test_fallback_limit();
  test_lookup_during_arena_growth();
  test_budgeted_arena();
  test_multi_tag_accounting();
  std::printf("PASS: host_pool_test\n");
  return 0;
}
