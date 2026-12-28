// Host backing and page translation for streamed attention.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "util/host_pool.h"

namespace engine::shared {

// Return a CPU-only slab, or null for pinned driver memory. Check the combined fallback allowance first.
HostSlab *init_kv_host(HostPool &pool, uint64_t bytes, uint64_t budget, uint64_t fallback, bool can_stage);

// Write-through rings preserve page class. A device ID below resident() denotes VRAM; higher IDs
// address the host by physical page, or by logical page in a one-layer pinned staging window.
class KvRing {
 public:
  struct Change {
    uint32_t slot, first, count;
  };
  struct Fetch {
    uint32_t page, ring;
  };

  KvRing(uint32_t slots, uint32_t npp, uint32_t physical, uint32_t per_slot, uint32_t classes, bool staged);
  uint32_t resident() const { return owner_.size(); }
  uint32_t physical(uint32_t slot, uint32_t logical) const;
  const uint32_t *table(uint32_t slot) const { return pages_.data() + size_t(slot) * npp_; }
  bool hot(uint32_t slot, uint32_t page) const { return table(slot)[page] < resident(); }

  void map(uint32_t slot, uint32_t first, std::span<const uint32_t> ids);
  // Claim a contiguous set of writes. Return the first page's old contents to fetch for a partial update.
  std::vector<Fetch> kvs_claim(uint32_t slot, uint32_t pos, uint32_t count);
  void kvs_drop(uint32_t slot, uint32_t pages);
  void invalidate(std::span<const uint32_t> physical);
  std::vector<Change> changes();

 private:
  uint32_t npp_, physical_, width_, classes_;
  bool staged_;
  std::vector<uint32_t> ids_, pages_, owner_;
  std::vector<Change> dirty_;
  uint32_t index(uint32_t slot, uint32_t page) const;
  void set(uint32_t slot, uint32_t page, uint32_t address);
  void drop(uint32_t slot, uint32_t page);
};

}  // namespace engine::shared
