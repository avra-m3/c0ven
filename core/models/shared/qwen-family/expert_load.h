// The gate, up and down matrices of a Qwen expert and the group's cache slots.
#pragma once

#include <array>
#include <functional>
#include <span>
#include <memory>
#include <utility>
#include <vector>

#include "cpu/experts.h"
#include "load/direct.h"
#include "load/gguf.h"
#include "models/shared/banks.h"
#include "models/shared/expert_misses.h"
#include "models/shared/expert_residency.h"
#include "ze/ze.h"

namespace engine::qwen_family {

struct ExpertCache {
  uint32_t gu_type = 0, down_type = 0;
  uint8_t *cache = nullptr;
  uint64_t slot_bytes = 0, up_off = 0, down_off = 0;
  int32_t *slot_map = nullptr;
};

struct ExpertMap {
  std::vector<int32_t> slot_of;              // expert -> slot on the cards, or -1
  std::vector<int32_t> stage_of;             // expert -> its slot in the prompt path's staging, or -1
  std::vector<uint32_t> uncached;            // the experts not on the cards, in staging order
  std::vector<ExpertWeights> weights;        // expert -> its matrices in the arena (misses only)
  std::vector<uint8_t *> arena;              // null on GPU or disk
  std::vector<uint8_t *> pieces;             // staging position -> its piece, for every expert the cards may leave out
};

struct HostLayer : ExpertMap {
  HostLayer(shared::ExpertBank bank, const GgufTensor &gate, const GgufTensor &up, const GgufTensor &down);
  const shared::ExpertBank bank;
  const CpuProduct product;
  // Copy indices and views, never weights. Reuse the old storage after publication.
  ExpertMap pending;
  void prepare() { pending = *this; }
  void publish() noexcept { std::swap(static_cast<ExpertMap &>(*this), pending); }
  struct PieceMove {
    uint8_t *to;
    const uint8_t *from;
    uint64_t bytes;
  };
  void refill(uint32_t in, int32_t slot, bool cold, std::vector<PieceMove> &moves);
  const uint64_t gate_bytes, down_bytes, gate_row_bytes;  // one expert in the file
  uint32_t down_parts = 1;                   // down in the arena as one region per card (write_down)
  struct Slice {
    uint32_t first = 0, rows = 0;
    uint64_t down0 = 0, down = 0;  // byte range in the rank-major arena
    ExpertCache layout;
  };
  std::array<Slice, 2> slices{};
  void store_down(uint8_t *dst, const uint8_t *src) const;
  void store_piece(uint8_t *dst, const DiskBacking::Lease &lease) const;
  uint64_t read_slot_bytes() const;  // includes widening all three file spans to direct I/O boundaries
  std::array<DiskSpan, 3> matrices{};  // one expert's gate, up and down at ID zero
  std::array<DiskSpan, 3> spans(uint32_t expert) const;
  shared::ExpertTier tier(uint32_t expert) const;
  ExpertWeights view(const uint8_t *p) const;
  ExpertWeights view(const DiskBacking::Lease &lease) const;
  ExpertWeights miss(uint32_t expert) const;
  // Bind both rank layouts before placement. Returns rank zero for single-layout callers.
  ExpertCache cache_layout(uint32_t width, uint32_t cut = 0);
  // Device cache runs from a checkpoint row or the arena's rank-major down projection.
  void pack_cache(uint8_t *dst, uint32_t rank, const ExpertWeights &expert) const;
  void stage(uint8_t *dst, uint32_t rank, const ExpertWeights &expert) const;
  // After routing, read only the requested disk experts. Fill the rest of the stage from RAM meanwhile.
  void stage_routed(std::span<const uint32_t> count, std::span<const uint8_t> done, uint32_t cpu_rows,
                    shared::MissLeases reads, const std::function<void(uint32_t, const ExpertWeights &)> &emit) const;
};

class ExpertJobs {
 public:
  explicit ExpertJobs(shared::ExpertResidency *store) : leases_(store ? &store->backing() : nullptr) {}

  // Expert IDs are local to one layer. The jobs and their disk views last until the next gather.
  const std::vector<CpuExperts::Job> &gather(const HostLayer &layer, auto route) {
    jobs_.clear();
    pending_.clear();
    leases_.retire();
    route([&](uint32_t id, uint32_t row, float weight) {
      const auto w = layer.miss(id);
      if (!w.gate) pending_.push_back({id, jobs_.size()});
      jobs_.push_back({w, row, weight});
    });
    leases_.gather(pending_, [&](uint32_t id) { return layer.spans(id); },
                   [&](size_t i, const auto &lease) { jobs_[i].expert = layer.view(lease); });
    return jobs_;
  }

 private:
  shared::MissLeases leases_;
  std::vector<shared::MissLeases::Request> pending_;
  std::vector<CpuExperts::Job> jobs_;
};

std::vector<std::unique_ptr<HostLayer>> bind_experts(const GgufModel &file, const shared::BankLayout &banks);
std::unique_ptr<shared::ExpertResidency> disk_tier(const GgufModel &file, std::span<const uint32_t> host,
                                                  std::span<const std::unique_ptr<HostLayer>> layers, uint32_t cards,
                                                  unsigned threads, DirectReader::Handles files = {});

struct ExpertPlacement {
  uint32_t cached, host_cap, positions;  // slots now, arena slots, staging slots at the cache floor
};

// When supplied, rank receives a compact score per expert before the cache is sorted by ID.
void place_experts(HostLayer &layer, const ExpertPlacement &p, std::span<const uint64_t> profile,
                   const std::function<uint8_t *(uint64_t)> &piece, std::span<float> rank = {});

struct ExpertRank {
  ExpertCache *cache;
  ze::List *upload;
};

struct ExpertLayer {
  HostLayer *host;
  uint32_t cached;
  std::vector<ExpertRank> ranks;
};

std::vector<uint64_t> read_routing_profile(const std::string &path, const shared::BankLayout &banks,
                                           bool allow_superset = false);

// All ranks of a layer cache the same expert IDs. On wake the arena already contains the uncached weights.
void pack_experts(DirectReader &reader, Pool &pool, const GgufModel &file, const std::vector<ExpertLayer> &layers,
                  uint32_t width, bool first);

}  // namespace engine::qwen_family
