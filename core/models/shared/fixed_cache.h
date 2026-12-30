// Fixed expert banks share the last page of one bank with the first bytes of the next.
// Keep the boundary mapped until close. Each bank can yield all of its interior pages independently.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/shared/kv_vm.h"
#include "ze/ze.h"

namespace engine::shared {

using CacheRegion = VmRegion<ze_physical_mem_handle_t>;

struct CachePages {
  uint8_t *va;
  uint64_t bytes;
  bool tail;
};

// The pages wholly inside a bank, and whether a partial page starts in this bank.
// An independently reserved KV or growable cache region owns all of its mapped pages.
inline CachePages cache_pages(const ze::Runtime &rt, const CacheRegion &region, uint64_t block) {
  if (!block || region.blocks.size() > (UINT64_MAX - region.fixed) / block)
    throw std::logic_error("invalid cache page count");
  const uint64_t n = region.fixed + region.blocks.size() * block;
  if (!n) return {};
  const auto offset = rt.vm_offset(region.va, n) % block;
  const auto skip = offset ? block - offset : 0;
  if (n <= skip) return {};
  const auto whole = (n - skip) / block * block;
  return {region.va + skip, whole, whole != n - skip};
}

class FixedCache {
 public:
  void reserve(ze::Runtime &rt, uint32_t card, uint64_t bytes, uint64_t block) {
    if (!block || bytes > UINT64_MAX - (block - 1)) throw std::logic_error("invalid fixed cache size");
    left_ = bytes;
    if (bytes) next_ = static_cast<uint8_t *>(rt.vm_reserve(card, vm_cdiv(bytes, block) * block));
  }

  CacheRegion take(uint64_t bytes) {
    if (!bytes) return {};
    if (bytes > left_) throw std::logic_error("expert bank exceeds cache reservation");
    CacheRegion region{next_, bytes, {}};
    next_ += bytes;
    left_ -= bytes;
    return region;
  }

  // Back in allocation order, immediately before filling each bank. A partial first
  // page was mapped by the preceding bank and may already contain live data.
  static void map(ze::Runtime &rt, uint32_t card, const CacheRegion &region, uint64_t block) {
    const auto p = cache_pages(rt, region, block);
    if (p.bytes) rt.vm_map(p.va, p.bytes, rt.vm_create(card, p.bytes));
    if (p.tail) rt.vm_map(p.va + p.bytes, block, rt.vm_create(card, block));
  }

 private:
  uint8_t *next_ = nullptr;
  uint64_t left_ = 0;
};

}  // namespace engine::shared
