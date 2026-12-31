// Shared checkpoint slab allocator (HugeTLB + pinned fallback, ADR-0093) and page-table validation (ADR-0107).
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/model.h"
#include "models/shared/align.h"
#include "util/host_pool.h"

namespace engine::shared {

// Owns persistent allocation state (backing kind and HugeTLB bounce buffer) for one model's checkpoint buffers.
// Precondition: release() must be called before allocating a new set of checkpoints (empty-before-allocate).
class CheckpointSlab {
 public:
  enum class Backing { none, pinned, hugetlb };

  uint8_t *bounce() const { return bounce_; }
  uint64_t bounce_bytes() const { return bounce_bytes_; }
  Backing backing() const { return backing_; }
  bool allocated() const { return backing_ != Backing::none; }

  static void report(const HostPool *pool, LoadInfo &info) {
    info.checkpoint_huge_bytes = pool ? pool->payload_bytes(HostPoolTag::checkpoints) : 0;
    info.huge_pages_mapped_bytes = (pool ? pool->total_mapped_bytes() : 0) + info.ngram_huge_bytes;
  }

  // Reserve the exact mapping before lower-priority allocations. It stays empty until allocate() carves it.
  static HostSlab *reserve(HostPool &pool, uint64_t budget, uint32_t count, uint64_t slot_bytes) {
    const uint64_t total = (uint64_t)count * align256(slot_bytes);
    if (auto *slab = pool.slab(HostPoolTag::checkpoints)) {
      if (slab->used_bytes() || slab->payload_bytes() != total || slab->mapped_bytes() > budget)
        throw std::logic_error("checkpoints: conflicting reservation");
      return slab;
    }
    return pool.alloc_slab(HostPoolTag::checkpoints, total, budget);
  }

  // Allocate `count` checkpoint buffers of `slot_bytes` each (256-byte aligned in the slab).
  // `bounce_need_fn` is invoked only when a HugeTLB slab is actually allocated (returning 0 defaults to `slot_bytes`).
  // On failure, releases any partial allocation, leaves `out` empty, and resets backing to none.
  template <class Rt, class BounceNeedFn>
  void allocate(Rt &rt, HostPool *pool, uint64_t budget, uint64_t fallback, LoadInfo &info, uint32_t count,
                uint64_t slot_bytes, std::vector<uint8_t *> &out, BounceNeedFn &&bounce_need_fn) {
    if (backing_ != Backing::none) throw std::logic_error("checkpoints: already allocated");
    out.assign(count, nullptr);
    if (!count) return report(pool, info);
    const uint64_t total = (uint64_t)count * align256(slot_bytes);
    HostSlab *slab = (pool && budget > 0) ? reserve(*pool, budget, count, slot_bytes) : nullptr;
    if (!slab && pool && budget > 0) pool->check_fallback(HostPoolTag::checkpoints, total, fallback);
    backing_ = slab ? Backing::hugetlb : Backing::pinned;
    try {
      if (slab) {
        const uint64_t requested = static_cast<uint64_t>(bounce_need_fn());
        const uint64_t need = requested ? requested : slot_bytes;
        if (need > bounce_bytes_) {
          if (bounce_) rt.free(bounce_);
          bounce_ = nullptr;
          bounce_bytes_ = 0;
          bounce_ = static_cast<uint8_t *>(rt.alloc_host(need));
          bounce_bytes_ = need;
        }
      }
      for (auto &p : out) p = slab ? slab->carve(slot_bytes, 256) : static_cast<uint8_t *>(rt.alloc_host(slot_bytes));
    } catch (...) {
      release(rt, pool, info, out);
      throw;
    }
    report(pool, info);
  }

  template <class Rt>
  void allocate(Rt &rt, HostPool *pool, uint64_t budget, uint64_t fallback, LoadInfo &info, uint32_t count,
                uint64_t slot_bytes, std::vector<uint8_t *> &out) {
    allocate(rt, pool, budget, fallback, info, count, slot_bytes, out, [] { return uint64_t{0}; });
  }

  template <class Rt>
  void release(Rt &rt, HostPool *pool, LoadInfo &info, std::vector<uint8_t *> &ptrs) {
    if (backing_ == Backing::hugetlb) {
      if (pool) pool->release_slab(HostPoolTag::checkpoints);
      if (bounce_) rt.free(bounce_);
      bounce_ = nullptr;
      bounce_bytes_ = 0;
    } else if (backing_ == Backing::pinned) {
      for (auto *p : ptrs)
        if (p) rt.free(p);
    }
    backing_ = Backing::none;
    ptrs.clear();
    report(pool, info);
  }

 private:
  Backing backing_ = Backing::none;
  uint8_t *bounce_ = nullptr;
  uint64_t bounce_bytes_ = 0;
};

struct PageTableLayout {
  uint32_t slots = 0;
  uint32_t pages_per_slot = 0;
  uint32_t kv_pages = 0;
  uint32_t page_classes = 1;
};

// Check that `pages` fit the slot's page table and match each logical page's parity class.
inline void validate_page_table_write(const PageTableLayout &layout, uint32_t slot, uint32_t first,
                                      std::span<const uint32_t> pages) {
  if (!layout.page_classes) throw std::invalid_argument("page_classes must be nonzero");
  if (!pages.empty() && !pages.data()) throw std::invalid_argument("pages pointer is null");
  if (slot >= layout.slots || first > layout.pages_per_slot || pages.size() > layout.pages_per_slot - first)
    throw std::runtime_error("pages out of the slot's table");
  for (size_t i = 0; i < pages.size(); i++)
    if (pages[i] >= layout.kv_pages || pages[i] % layout.page_classes != (first + i) % layout.page_classes)
      throw std::runtime_error("page " + std::to_string(pages[i]) + " cannot hold logical page " +
                               std::to_string(first + i));
}


// Check that pages[0..n) are non-null (when n > 0) and within [0, kv_pages).
inline void validate_page_ids(const uint32_t *pages, uint32_t n, uint32_t kv_pages) {
  if (n && !pages) throw std::invalid_argument("missing page list");
  for (uint32_t i = 0; i < n; i++)
    if (pages[i] >= kv_pages) throw std::runtime_error("page " + std::to_string(pages[i]) + " out of the pool");
}

}  // namespace engine::shared
