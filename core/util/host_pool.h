// Centralized owner of reserved huge-page host allocations (MAP_HUGETLB) across arena, n-gram, streamed KV and
// checkpoint slabs. Owns the underlying mmap lifetimes and tracks both page-rounded mapped bytes and payload bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace engine {

enum class HostPoolTag { arena, ngram, kv, checkpoints, vision };

const char *host_pool_tag_name(HostPoolTag tag);

// A contiguous reserved huge-page slab with linear bump carving up to payload_bytes.
class HostSlab {
 public:
  HostSlab() = default;
  HostSlab(uint8_t *base, size_t mapped_bytes, size_t payload_bytes, HostPoolTag tag)
      : base_(base), mapped_bytes_(mapped_bytes), payload_bytes_(payload_bytes), tag_(tag) {}

  uint8_t *base() const { return base_; }
  size_t mapped_bytes() const { return mapped_bytes_; }
  size_t payload_bytes() const { return payload_bytes_; }
  size_t used_bytes() const { return used_bytes_; }

  // Advances used_bytes to an aligned offset and returns a suballocation inside [0, payload_bytes).
  // Throws std::logic_error before mutating state if the slab cannot fit the request.
  uint8_t *carve(size_t bytes, size_t align = 256);

 private:
  uint8_t *base_ = nullptr;
  size_t mapped_bytes_ = 0;
  size_t payload_bytes_ = 0;
  size_t used_bytes_ = 0;
  HostPoolTag tag_ = HostPoolTag::arena;
};

class HostPool {
 public:
  struct Hooks {
    size_t huge_page_size = 0;  // 0: detect from /proc/meminfo
    std::function<void *(void *addr, size_t len, int prot, int flags)> map;
    std::function<int(void *addr, size_t len)> unmap;
  };

  HostPool();
  explicit HostPool(Hooks hooks);
  ~HostPool();
  HostPool(const HostPool &) = delete;
  HostPool &operator=(const HostPool &) = delete;

  size_t huge_page_size() const { return huge_page_size_; }

  // Maps one arena piece (MAP_HUGETLB). Returns nullptr and logs once when reserved pages run out.
  void *alloc_arena_piece(size_t bytes, size_t piece_index);

  // Both pools stay alive through the transaction. Only the returned commit action
  // changes which pool unmaps the borrowed huge-page arena piece.
  std::function<void()> borrow_piece(HostPool &from, uint8_t *base);

  // Maps n-gram table whole in RAM (first huge_bytes in MAP_HUGETLB, contiguous remainder in ordinary anonymous memory),
  // or returns nullptr when huge_bytes cannot be mapped (logging as Ngram previously did). Sets out_ordinary_bytes if
  // an ordinary contiguous tail was mapped after huge_bytes.
  uint8_t *map_ngram_ram(size_t ram_bytes, size_t huge_bytes, size_t *out_ordinary_bytes = nullptr);

  // Maps n-gram row cache in MAP_HUGETLB | MAP_POPULATE. Returns nullptr and logs when reserved pages are short.
  uint8_t *map_ngram_cache(size_t huge_bytes);
  void release_ngram();

  // Allocates a single page-rounded MAP_HUGETLB | MAP_POPULATE slab for tag when round_up(payload_bytes, page) fits
  // inside budget_bytes. Returns nullptr on budget shortfall or mmap failure.
  HostSlab *alloc_slab(HostPoolTag tag, size_t payload_bytes, size_t budget_bytes);
  HostSlab *slab(HostPoolTag tag);
  const HostSlab *slab(HostPoolTag tag) const;
  void release_slab(HostPoolTag tag);

  // Before pinning a failed slab's replacement. KV persists across wakes; each checkpoint pool replaces the last.
  void check_fallback(HostPoolTag tag, uint64_t bytes, uint64_t limit);

  // At open, claim a mapping's page rounding once, after the primary payload. Returns a cache-line aligned
  // pointer valid until the mapping is released, or nullptr if absent, already claimed or too small.
  uint8_t *claim_padding(HostPoolTag tag, size_t bytes);

  // Actual backed payload bytes per tag (or 0 when not backed in the pool).
  uint64_t payload_bytes(HostPoolTag tag) const;
  // Page-rounded MAP_HUGETLB bytes currently mapped per tag or across the entire pool.
  uint64_t mapped_bytes(HostPoolTag tag) const;
  uint64_t total_mapped_bytes() const;

  // True if p lies anywhere inside an active HostPool mapping (hugetlb or ordinary tail managed by this pool).
  bool contains(const void *p) const;

  static size_t detect_huge_page_size();

 private:
  struct Mapping {
    uint8_t *base = nullptr;
    size_t mapped_bytes = 0;
    size_t payload_bytes = 0;
    HostPoolTag tag = HostPoolTag::arena;
    bool hugetlb = true;
    bool padding_claimed = false;
    bool owned = true;
  };

  static constexpr size_t tag_index(HostPoolTag tag) { return static_cast<size_t>(tag); }
  size_t round_up_page(size_t n) const;
  void *do_map(void *addr, size_t len, int prot, int flags);
  void do_unmap(void *addr, size_t len);
  void remove_tag_mappings(HostPoolTag tag);

  Hooks hooks_;
  size_t huge_page_size_ = 0;
  bool arena_short_ = false;
  uint64_t kv_fallback_bytes_ = 0;
  std::unique_ptr<HostSlab> slabs_[static_cast<size_t>(HostPoolTag::vision) + 1];
  // Only arena growth overlaps lookups. Other mappings change at open, sleep or wake with swaps stopped.
  mutable std::mutex mappings_mu_;
  std::vector<Mapping> mappings_;
};

}  // namespace engine
