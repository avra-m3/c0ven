// Nano trunk mixers. Calls complete on card zero before returning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "models/nemochonk/gdp.h"

namespace engine::nemochonk {

class Mixers {
 public:
  // Context counts tokens per slot. Zero pages gives every slot a disjoint full context.
  // Borrow runtime, library and weights for this object's lifetime.
  Mixers(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t context, uint32_t max_rows,
         uint32_t slots = 1, uint32_t pages = 0);
  ~Mixers();

  // Clear GDP history and state. Page contents and mappings survive for prefix reuse.
  void reset(uint32_t slot = 0);
  uint32_t kv_pages() const;
  uint32_t pages_per_slot() const;
  // Map n logical pages from first to physical IDs in the host array.
  void set_pages(uint32_t slot, uint32_t first, const uint32_t *pages, uint32_t n);
  // Copy the first cells of a physical page across all K, V and index caches.
  void copy_page(uint32_t dst, uint32_t src, uint32_t cells);

  // The host checkpoint holds only GDP. The caller keeps the corresponding pages and position.
  size_t checkpoint_bytes() const;
  void save(uint32_t slot, void *dst);
  void load(uint32_t slot, const void *src);

  struct StateHash {
    uint64_t gdp, pages;
    size_t page_bytes;
  };
  // Read GDP, the device page IDs and whole K/V/index pages covering tokens.
  // Serialize with all state changes. Invalid mappings and device errors throw.
  StateHash state_hash(uint32_t slot, uint32_t tokens);

  // Replay diagnostics. Borrow this layer's device buffers until destruction.
  GDP::Cache gdp_cache(uint32_t schedule_index, uint32_t slot = 0);
  struct GdpCapture {
    uint16_t *projected, *gated;  // Caller-owned device BF16 [n,GDP::C] and [n,GDP::V].
  };

  // Append n consecutive tokens at pos to the M or * at schedule_index. Decode takes one row.
  // Both device BF16 buffers have 3072 columns and capacity rounded up to eight rows.
  void run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized,
           uint16_t *output, const GdpCapture *capture = nullptr, uint32_t slot = 0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk
