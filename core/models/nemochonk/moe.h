// One shortcut MoE. The two residuals straddle the mixer; the output precedes its FFN writer.
#pragma once

#include <memory>

#include "models/nemochonk/experts.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/router.h"
#include "models/shared/kv_share_vm.h"

namespace engine::nemochonk {

class PeerBuffers;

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
  static void check_banks(const shared::BankLayout &banks, uint32_t prompt_rows);

  Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads, bool rare_on_cpu = false);
  ~Moe();
  void peer_buffers(PeerBuffers &buffers);
  void time_products(bool enabled);  // device timestamps for synchronous runs

  // The shortcut reads the pre-mixer residual. Keep the MoE scratch exclusive until
  // complete. Destroying an unfinished shortcut joins any outstanding CPU work.
  class Shortcut {
    friend class Moe;
    Shortcut(uint32_t layer, uint32_t rows, bool prompt, std::span<const ResidentExpert> entries)
        : layer(layer), rows(rows), prompt(prompt), entries(entries) {}

    uint32_t layer, rows;
    bool prompt;
    std::span<const ResidentExpert> entries;
    std::array<const uint8_t *, 2> cache{};
    MoeTimes times;
    std::vector<Experts::Job> hits;
    std::vector<MissJob> staged;
    bool shared_reader = false, projected = false;
    Completion<MissStats> cpu;
  };
  // Single rank, with run's inputs. A ready norm is in shortcut_norm_buf for route,
  // norm_buf for complete. Complete consumes the shortcut on the same MoE.
  Shortcut route(uint32_t layer, uint32_t rows, const uint16_t *pre, const Routes *forced, bool prompt,
                 bool norm_ready = false);
  MoeTimes complete(Shortcut work, const uint16_t *post, uint16_t *routed, uint16_t *output,
                    bool norm_ready = false);

  // Synchronous. Inputs and outputs are device BF16. forced, if supplied, holds host
  // [rows,10] pairs. Otherwise use the shortcut gate. selected stays valid until the next run.
  // Set prompt for prompt rows. Multiple rows always use prompt tiles, even during decode.
  MoeTimes run(uint32_t layer, uint32_t rows, const uint16_t *pre, const uint16_t *post,
               uint16_t *routed, uint16_t *output, const Routes *forced, bool prompt = false);
  // Both cards supply the same residuals and receive the same routed and combined outputs.
  MoeTimes run_pair(uint32_t layer, uint32_t rows, const uint16_t *pre0, const uint16_t *pre1,
                    const uint16_t *post0, const uint16_t *post1, uint16_t *sum0, uint16_t *sum1,
                    uint16_t *output0, uint16_t *output1, const Routes *forced, bool prompt = false,
                    bool shortcut_norm_ready = false, bool ffn_norm_ready = false);
  // Shortcut-MoE prompt prefetch: record gate + project_input before the preceding mixer,
  // then start async host-to-GPU expert DMA while the mixer runs on the compute engine.
  bool can_prefetch() const;
  // Dense and shared projections run at different schedule indices. Each borrows one local tile.
  uint16_t *ffn_hidden(uint32_t card) const;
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
  static constexpr uint32_t rounds = 81, layers = routed_layers;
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
  // Borrow optional swap counters and prompt profile. All three use the target bank rows.
  void enable_routing(std::vector<float> *use, std::vector<float> *prompt_use, std::vector<uint32_t> *profile = nullptr);
  // Choose replacements and read outgoing slots in the background. Keep placement fixed
  // until finish_swaps publishes up to limit choices between steps (zero discards them).
  void prepare_swaps(uint32_t limit);
  uint32_t finish_swaps(uint32_t limit);
  // Throws if an upload could have overwritten part of an active slot.
  void require_valid() const;
  void check_swaps(shared::SwapGate &gate, bool kv_short) const;
  bool swaps_ready() const;
  bool swaps_settled() const;
  // Mapped empty slots can receive host or disk experts in parallel with the current decode.
  // finish_swaps publishes the completed prefix. The rest of the slots stay empty.
  void prepare_refills(std::span<const shared::RefillChoice> refills);
  // Return borrowed slots to their backing tiers. Only host-bound victims require a download.
  void prepare_evictions(std::span<const shared::LayerEvict> plan);
  void finish_evictions();
  void move_expert_slot(uint32_t layer_idx, uint32_t from_slot, uint32_t to_slot);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk
