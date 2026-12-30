// Nano text weights and packed routed experts.
#pragma once

#include <array>
#include <ze_api.h>
#include <map>
#include <unordered_map>
#include <memory>
#include <span>

#include "cpu/arena.h"
#include "cpu/experts.h"
#include "load/direct.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/weights.h"
#include "models/shared/expert_movement.h"
#include "models/shared/kv_vm.h"
#include "util/host_pool.h"

namespace engine {
struct LoadInfo;
}

namespace engine::ze {
class Runtime;
}

namespace engine::nemochonk {

// The draft block follows the target schedule but has its own checkpoint namespace.
inline constexpr uint32_t draft_layer = 72;
inline std::string layer_prefix(uint32_t layer) {
  return layer == draft_layer ? "mtp_layers.0." : "layers." + std::to_string(layer) + ".";
}

struct LayerPlan {
  uint32_t layer, gpu, host, disk;
  // In descending priority, including the GPU prefix. Empty means ascending IDs for load-only tests.
  std::vector<uint32_t> order = {};
  bool owned = true;
};

using Tier = shared::ExpertTier;

// Card 0's file slice, relative to the tensor start. Card 1 gets the other half or a replica.
struct SplitTensor {
  std::string name;
  uint64_t rows, row_bytes, stride;
};

// Validate a two-card descriptor against its loaded weight (including its packed scale).
void check_split(const SplitTensor &descriptor, const Weight &weight);

struct ResidentExpert {
  uint32_t layer, id;
  Tier tier;
  uint8_t *data;  // null for disk, otherwise the four parts without gaps
  std::array<DiskSpan, 4> spans;  // W1/W2, each either packed or codes then scales
  uint32_t slot = UINT32_MAX;  // packed GPU cache slot, absent on host and disk
  uint8_t *data1 = nullptr;  // card 1's four packed planes for a two-card GPU expert

  // GGUF holds two matrices; safetensors holds their four planes separately.
  std::span<const DiskSpan> reads() const { return {spans.data(), spans[2].bytes ? 4u : 2u}; }
  std::span<const uint8_t> plane(const DiskBacking::Lease &lease, size_t index) const;
  // Borrow the original planes until compute_many returns. Keep the arena or this expert's lease alive.
  ExpertWeights cpu_weights(const DiskBacking::Lease *lease = nullptr) const;
  // Borrow one card's contiguous part of a pre-split two-card host expert.
  ExpertWeights cpu_weights_half(uint32_t card, ExpertPartition parts = ExpertPartition(true)) const;
};

std::array<DiskSpan, 4> expert_spans(const Weights &weights, uint32_t layer, uint32_t id);

// All stages allocate in checkpoint order. A piece's tail can hold the next stage's first experts.
struct ExpertArena {
  explicit ExpertArena(uint64_t reserved) : pieces(1ull << 30, cpu::Arena::Policy::thp, reserved, &pool) {}
  HostPool pool;
  cpu::Arena pieces;
};

struct Rebind;

class Residency {
 public:
  // rt and any bank offsets must outlive this object. Other inputs are borrowed during loading. For two cards,
  // supply one slice per loaded file tensor, including expert scales but excluding qscale.
  // hugetlb_arena permits reserved pages up to the plan's whole arena pieces.
  Residency(ze::Runtime &rt, const Weights &w, const std::vector<LayerPlan> &plan,
            std::span<const SplitTensor> split = {}, bool hugetlb_arena = false, bool share_kv = false,
            std::shared_ptr<ExpertArena> shared_arena = {}, shared::BankRows rows = {0, 0}, uint32_t cut = 0,
            DirectReader::Handles files = {}, bool deferred = false);

  void bind(ze::Runtime &rt, Rebind *tx);
  const Weights &metadata() const { return metadata_; }
  const shared::BankRows banks;
  shared::SwapTables swap_tables() const;
  shared::BankRange checkpoint_row(uint32_t layer) const {
    return layer < draft_layer ? rows_by_layer_[layer] : shared::BankRange{};
  }
  std::span<ResidentExpert> row(uint32_t i) { return banks.range(i).row(std::span(experts)); }
  std::span<const ResidentExpert> row(uint32_t i) const { return banks.range(i).row(std::span(experts)); }
  std::span<const uint32_t> order(uint32_t row) const { return layer_plans_.at(row).order; }
  bool owns(uint32_t row) const { return layer_plans_.at(row).owned; }
  std::vector<ResidentExpert> experts;  // [plan row][expert ID], independent of cache slot
  std::vector<ResidentExpert> draft_experts;  // optional, GPU slot == expert ID at every depth
  std::map<std::string, uint8_t *> trunk, trunk1;
  uint32_t dense_width;
  const ExpertPartition parts;
  bool split_host = false;  // two-card host experts are pre-split [card0 | card1] for contiguous DMA
  DiskBacking &backing() { return storage_.backing(); }
  const DiskBacking &backing() const { return storage_.backing(); }
  DirectReader &reader() { return storage_.reader(); }
  cpu::Arena &arena() { return arena_; }
  HostPool &host_pool() { return pool_; }
  // Read one disk expert into a packed slot in card order, on the swap worker.
  void promote(const ResidentExpert &expert, uint8_t *slot);
  void report_huge_pages(LoadInfo &info) const;
  // Release GPU allocations while keeping host experts, arena, reader and disk backing alive.
  void release_device(ze::Runtime &rt);
  // Reload GPU trunk and GPU-tier experts into their saved cache slots. Keeps asleep on failure.
  void reload_device(ze::Runtime &rt);
  bool asleep() const { return asleep_; }
  bool vm_backed() const { return share_kv_; }
  uint64_t vm_block() const { return vm_blk_; }
  // Initial floor-only VmRegions (one per MoE layer) when share_kv is enabled.
  auto &vm_cache_regions(uint32_t card) { return vm_cache_floor_.at(card); }
  const std::vector<shared::VmRegion<ze_physical_mem_handle_t>> &vm_cache_regions(uint32_t card) const;

 private:
  std::array<shared::BankRange, draft_layer> rows_by_layer_{};
  struct TrunkLayout {
    uint64_t bytes = 0, stride = 0;
  };
  void load_device(ze::Runtime &rt, bool first, Rebind *tx = nullptr);
  bool asleep_ = false;
  bool share_kv_ = false;
  uint64_t vm_blk_ = 0;
  std::array<std::vector<shared::VmRegion<ze_physical_mem_handle_t>>, 2> vm_cache_floor_;
  uint32_t cards_ = 1;
  uint64_t trunk_allocated_ = 0, gpu_bytes_ = 0, payload_bytes_ = 0;
  Weights metadata_;
  std::map<std::string, TrunkLayout> trunk_parts_;
  std::array<uint64_t, 4> expert_strides_{};
  std::vector<LayerPlan> layer_plans_;
  struct Free {
    ze::Runtime &rt;
    void operator()(uint8_t *p) const noexcept;
  };
  using Allocation = std::unique_ptr<uint8_t, Free>;
  std::vector<Allocation> device_;
  std::shared_ptr<ExpertArena> host_;
  HostPool &pool_;
  cpu::Arena &arena_;
  shared::ExpertResidency storage_;
};

}  // namespace engine::nemochonk
