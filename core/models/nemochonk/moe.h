// One shortcut MoE. The two residuals straddle the mixer; the output precedes its FFN writer.
#pragma once

#include <memory>

#include "models/nemochonk/router.h"

namespace engine::nemochonk {

class Pair;

struct Routes {
  const int32_t *ids;
  const float *weights;
};

struct MoeTimes {
  // Routed ranks by placement. GPU and host bytes are packed weights per rank,
  // not bus traffic. Disk bytes sum aligned read requests per distinct expert.
  uint32_t gpu = 0, host = 0, disk = 0;
  uint64_t gpu_bytes = 0, host_bytes = 0, disk_bytes = 0;

  // Device time for routed expert products (including staged batches), excluding
  // the shared FFN. CPU time is elapsed miss batch work, including input prep
  // and compute for arena and disk experts, excluding waits for disk leases.
  double gpu_ms = 0, cpu_ms = 0;
  // Each read spans prefetch submission through reader pool completion. Wait
  // counts only time retrieving pending batches on the consuming thread.
  double read_ms = 0, wait_ms = 0;
  // Host interval from list submission through synchronization (includes shared
  // FFN and waits), intersected with the union of reads and CPU work (prompt:
  // copies instead of CPU work). read_overlap_ms uses only the reads.
  double overlap_ms = 0, read_overlap_ms = 0;
  // Join is the CPU future's tail after list synchronization. In a chain,
  // join and wall are the slower card's device join (kernel or event wait) and MoE span.
  double join_ms = 0, wall_ms = 0;
  // Prompt transfers count distinct experts, while gpu/host/disk count routed ranks.
  uint32_t staged_host = 0, staged_disk = 0, stage_batches = 0;
  uint64_t copy_bytes = 0;
  // Copy intervals include submission through completion. stage_wait_ms is device time
  // waiting for staged events, distinct from the host's wait_ms for disk leases.
  double copy_ms = 0, read_copy_overlap_ms = 0, stage_wait_ms = 0, staged_gpu_ms = 0;

  // Sum sequential layers of one forward. Overlapping fields are not additive
  // with one another; wall_ms is the elapsed time inside MoE calls.
  MoeTimes &operator+=(const MoeTimes &layer);
};

class Moe {
 public:
  static constexpr uint32_t max_capacity = 1u << 17;

  Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads);
  ~Moe();

  // Synchronous. Inputs and outputs are device BF16. forced, if supplied, holds host
  // [rows,10] pairs. Otherwise use the shortcut gate. selected stays valid until the next run.
  // Set prompt for a one-row prompt. Multiple rows always use the GPU prompt path.
  MoeTimes run(uint32_t layer, uint32_t rows, const uint16_t *pre, const uint16_t *post,
               uint16_t *routed, uint16_t *output, const Routes *forced, bool prompt = false);
  // Both cards supply the same residuals and receive the same routed and combined outputs.
  MoeTimes run_pair(uint32_t layer, uint32_t rows, const uint16_t *pre0, const uint16_t *pre1,
                    const uint16_t *post0, const uint16_t *post1, uint16_t *sum0, uint16_t *sum1,
                    uint16_t *output0, uint16_t *output1, const Routes *forced, bool prompt = false);
  // Shortcut-MoE prompt prefetch: record gate + project_input before the preceding mixer,
  // then start async host-to-GPU expert DMA while the mixer runs on the compute engine.
  bool can_prefetch() const;
  uint16_t *norm_buf(uint32_t card) const;
  uint16_t *shortcut_norm_buf(uint32_t card) const;
  void prefetch_gate(ze::List &list, uint32_t card, uint32_t layer, uint32_t rows, const uint16_t *pre,
                     bool norm_ready = false);
  void prefetch_stage(uint32_t layer, uint32_t rows);
  Router::Selection selected(uint32_t card = 0) const;
  struct Products {
    const uint16_t *shortcut, *shared_input, *down, *shared, *latent, *up;
  };
  // Card zero's BF16 products after a synchronous draft run. Borrow until the next MoE.
  Products products() const;

  // At most eight sparse candidate exchanges in addition to the 73 mandatory rounds.
  static constexpr uint32_t rounds = 81, layers = 28;
  struct IO {
    const uint16_t *pre, *post;
    uint16_t *sum, *output;
  };
  void record(Pair &chain, uint32_t round, uint32_t index, uint32_t layer, IO first, IO second,
              const Routes *forced, bool timed, uint32_t rows,
              bool shortcut_norm_ready = false, bool ffn_norm_ready = false);
  // Record the all-GPU-resident draft MoE layer (rows <= kRows) onto chain without host syncs.
  void record_draft(Pair &chain, uint32_t round, IO first, IO second, uint32_t rows);
  // Set row count before replaying a pre-recorded draft command list.
  void prepare_draft(uint32_t rows);
  // Reset doorbell packets and row count before replaying a pre-recorded decode command list.
  void prepare_decode(uint32_t rows, bool timed);
  // Call between submit and wait. If either card disables polling, service submits
  // and drains the split lists and releases both cards with one event per layer.
  double service(Pair &chain);
  MoeTimes result(uint32_t index) const;
  // Adaptive expert swaps: attach caller-owned [layers * experts] routing count vectors (nullable).
  void enable_routing(std::vector<float> *use, std::vector<float> *prompt_use);
  // Swap a host-tier expert into a GPU-tier expert's cache slot, preserving pre-split two-card arena layout.
  void swap_experts(uint32_t layer_idx, uint32_t in_id, uint32_t out_id);
  // KV-sharing dynamic slot operations (share_kv): promote a host expert into a dynamic GPU slot
  // (reserving its pre-split arena buffer for later eviction), evict a GPU expert back to a reserved
  // arena buffer, and compact a surviving GPU expert from `from_slot` to `to_slot`.
  void refill_expert(uint32_t layer_idx, uint32_t expert_id, uint32_t slot);
  void evict_expert(uint32_t layer_idx, uint32_t expert_id);
  void move_expert_slot(uint32_t layer_idx, uint32_t from_slot, uint32_t to_slot);
  uint32_t free_host_slots(uint32_t layer_idx) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk
