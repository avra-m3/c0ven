// Nano trunk mixers. Standalone calls complete on all cards before returning.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/nemochonk/gdp.h"
#include "models/shared/kv_share_vm.h"
#include "models/shared/kv_stream.h"
#include "models/shared/reshard.h"

namespace engine::nemochonk {

class PeerBuffers;

class Pair;

class Mixers {
 public:
  // Context counts tokens per slot. Zero pages gives every slot a disjoint full context.
  // Borrow runtime, library and weights for this object's lifetime.
  Mixers(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t context, uint32_t max_rows,
         uint32_t slots = 1, uint32_t pages = 0, bool share_kv = false, bool verify = false,
         uint32_t resident_cells = 0, uint32_t page_classes = 0);
  ~Mixers();
  void peer_buffers(PeerBuffers &buffers);

  // The runtime owns pinned allocations. The model keeps these bindings through sleep.
  struct Backing {
    shared::KvHost storage;
    bool staged() const { return storage.slab != nullptr; }
    std::array<uint16_t *, 2> staging{};
  };
  uint64_t host_bytes() const;
  // Bind the authoritative physical pool before the first pass and again after wake.
  void init_kv_host(Backing &backing);
  void kvs_claim(uint32_t slot, uint32_t pos, uint32_t tokens);
  void kvs_drop(uint32_t slot, uint32_t pages);
  bool staged() const;

  // Clear GDP history and state. Page contents and mappings survive for prefix reuse.
  void reset(uint32_t slot = 0);
  void migrate(shared::Transfer &copy, Mixers &source, std::span<const uint32_t> pages,
               std::span<const uint32_t> positions);
  uint32_t kv_pages() const;
  uint32_t pages_per_slot() const;
  // Map n logical pages from first to physical IDs in the host array. On two cards parity must match.
  void set_pages(uint32_t slot, uint32_t first, const uint32_t *pages, uint32_t n);
  void unmap_pages(uint32_t slot, uint32_t first);
  // Copy the first cells of a physical page across K, V and any active index. Both IDs must share a class.
  void copy_page(uint32_t dst, uint32_t src, uint32_t cells);
  // Whole pages to and from host memory for the disk tier. K and V are replicated across cards;
  // each page's active index keys live on card p % cards.
  uint64_t kv_page_bytes() const;
  void read_pages(const uint32_t *pages, uint32_t n, uint8_t *dst);
  void write_pages(const uint32_t *pages, uint32_t n, const uint8_t *src);

  // The host checkpoint holds only GDP in full head order. The caller keeps the pages and position.
  size_t checkpoint_bytes() const;
  void save(uint32_t slot, void *dst);
  void load(uint32_t slot, const void *src);
  // Serial verification saves a snapshot per step. Batched GDP writes the same snapshots directly.
  void save_verification_row(uint32_t slot, uint32_t row);
  // Publish the last retained GDP snapshot of each validated run.
  void commit_runs(const CommitPlan &plan);

  struct StateHash {
    uint64_t gdp, pages;
    size_t page_bytes;
  };
  // Read GDP, the device page IDs and whole K/V/index pages covering tokens.
  // A single card with context <= 2048 never writes index keys. Both audit modes omit that plane.
  // Serialize with all state changes. Invalid mappings and device errors throw.
  // With valid, collect live target or draft cells in card/layer/plane order.
  StateHash state_hash(uint32_t slot, uint32_t tokens, std::vector<uint8_t> *valid = nullptr, bool draft = false);
  // Consecutive shifted pairs already normalized for the draft attention layer.
  void store_history(uint32_t slot, uint32_t pos, uint32_t n, const uint16_t *first, const uint16_t *second);
  // Multi-slot shifted pairs (rows <= kRows) already normalized for the draft attention layer.
  void store_history_batch(const StepPlan &batch, const uint16_t *first, const uint16_t *second);

  struct GdpCapture {
    uint16_t *projected, *gated;  // Caller-owned device BF16 [n,GDP::C] and [n,GDP::V].
  };

  // Next attention run: write logical positions to host [n,2048], min(pos+r+1,2048)
  // valid entries per row. Throw if the two cards disagree. If pos+n > 2048,
  // optional host_scores [n,pos+n] receives raw scores, zero after pos+r.
  void capture_cells(uint32_t *host_cells, float *host_scores = nullptr);

  // Append n consecutive tokens at pos to the M or * at schedule_index. Decode takes one row
  // or a batch of distinct slots or verification runs, as in run_pair.
  // Both device BF16 buffers have 3072 columns and capacity rounded up to eight rows.
  void run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized,
           uint16_t *output, const GdpCapture *capture = nullptr, uint32_t slot = 0, const StepPlan *batch = nullptr);
  // Split decode takes distinct slots or, for a window, one consecutive run per slot. Capture stride is the
  // longest prefix. All mixers on chain share that plan and borrow buffers until wait().
  void run_pair(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized0,
                const uint16_t *normalized1, uint16_t *output0, uint16_t *output1, uint32_t slot = 0,
                Pair *chain = nullptr, uint32_t *next_round = nullptr, const StepPlan *batch = nullptr);
  // Update fixed host-USM StepPlan and counts before replaying a pre-recorded decode command list.
  void prepare_decode(uint32_t rows, const StepPlan &batch);
  // Level Zero VM metadata when constructed with share_kv == true.
  const std::vector<shared::KvRegionSpec> &vm_kv_specs() const;
  const std::vector<shared::VmRegion<ze_physical_mem_handle_t>> &vm_kv_regions(uint32_t card) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk
