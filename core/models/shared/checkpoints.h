// Shared checkpoint slab allocator (HugeTLB + pinned fallback, ADR-0093) and page-table validation (ADR-0107).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/model.h"
#include "models/shared/quant_ops.h"
#include "util/host_pool.h"

namespace engine::shared {

struct CheckpointSlab {
  HostPool *pool = nullptr;
  uint64_t budget = 0;
  uint64_t fallback = UINT64_MAX;
  uint8_t *bounce = nullptr;
  uint64_t bounce_bytes = 0;

  void report(LoadInfo &info) const {
    info.checkpoint_huge_bytes = pool ? pool->payload_bytes(HostPoolTag::checkpoints) : 0;
    info.huge_pages_mapped_bytes = pool ? pool->total_mapped_bytes() : 0;
  }

  // Allocate `count` checkpoint buffers of `slot_bytes` each (256-byte aligned in the slab).
  // `bounce_need` overrides the pinned staging buffer size when backed by HugeTLB (0 defaults to `slot_bytes`).
  void allocate(auto &rt, LoadInfo &info, uint32_t count, uint64_t slot_bytes, std::vector<uint8_t *> &out,
                uint64_t bounce_need = 0) {
    out.assign(count, nullptr);
    if (!count) return report(info);
    const uint64_t total = (uint64_t)count * model_ops::align256(slot_bytes);
    HostSlab *slab = (pool && budget > 0) ? pool->alloc_slab(HostPoolTag::checkpoints, total, budget) : nullptr;
    if (!slab && pool && budget > 0) pool->check_fallback(HostPoolTag::checkpoints, total, fallback);
    try {
      if (slab) {
        const uint64_t need = bounce_need ? bounce_need : slot_bytes;
        if (need > bounce_bytes) {
          if (bounce) rt.free(bounce);
          bounce = nullptr;
          bounce_bytes = 0;
          bounce = static_cast<uint8_t *>(rt.alloc_host(need));
          bounce_bytes = need;
        }
      }
      for (auto &p : out) p = slab ? slab->carve(slot_bytes, 256) : static_cast<uint8_t *>(rt.alloc_host(slot_bytes));
    } catch (...) {
      release(rt, info, out);
      throw;
    }
    report(info);
  }

  void release(auto &rt, LoadInfo &info, std::vector<uint8_t *> &ptrs) {
    if (pool && pool->slab(HostPoolTag::checkpoints)) {
      pool->release_slab(HostPoolTag::checkpoints);
      if (bounce) rt.free(bounce);
      bounce = nullptr;
      bounce_bytes = 0;
    } else {
      for (auto *p : ptrs)
        if (p) rt.free(p);
    }
    ptrs.clear();
    report(info);
  }
};

// Check that pages[0..n) fit the slot's page table and match each logical page's parity class.
inline void validate_page_table_write(uint32_t slot, uint32_t slots, uint32_t first, uint32_t npp,
                                      const uint32_t *pages, uint32_t n, uint32_t kv_pages, uint32_t page_classes) {
  if (slot >= slots || first > npp || n > npp - first) throw std::runtime_error("pages out of the slot's table");
  for (uint32_t i = 0; i < n; i++)
    if (pages[i] >= kv_pages || pages[i] % page_classes != (first + i) % page_classes)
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
