// Nano text weights and packed routed experts.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <span>

#include "cpu/arena.h"
#include "cpu/experts.h"
#include "load/direct.h"
#include "models/nemochonk/weights.h"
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
  // GPU slots first, then arena and disk. Empty means ascending IDs for load-only tests.
  std::vector<uint32_t> order = {};
};

enum class Tier { gpu, host, disk };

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
  std::array<DiskSpan, 4> spans;  // W1 codes, W1 scales, W2 codes, W2 scales
  uint32_t slot = UINT32_MAX;  // packed GPU cache slot, absent on host and disk
  uint8_t *data1 = nullptr;  // card 1's four packed planes for a two-card GPU expert

  // Borrow the original planes until compute_many returns. Keep the arena or this expert's lease alive.
  ExpertWeights cpu_weights(const DiskBacking::Lease *lease = nullptr) const;
  // Borrow one card's half (hidden/2) of a pre-split two-card host expert.
  ExpertWeights cpu_weights_half(uint32_t card) const;
};

std::array<DiskSpan, 4> expert_spans(const Weights &weights, uint32_t layer, uint32_t id);

class Residency {
 public:
  // rt must outlive this object. Other inputs are borrowed during loading. For two cards,
  // supply one slice per loaded file tensor, including expert scales but excluding qscale.
  // hugetlb_arena permits reserved pages up to the plan's whole arena pieces.
  Residency(ze::Runtime &rt, const Weights &w, const std::vector<LayerPlan> &plan,
            std::span<const SplitTensor> split = {}, bool hugetlb_arena = false);

  std::vector<ResidentExpert> experts;  // [plan row][expert ID], independent of cache slot
  std::vector<ResidentExpert> draft_experts;  // optional, GPU slot == expert ID at every depth
  std::map<std::string, uint8_t *> trunk, trunk1;
  bool split_host = false;  // two-card host experts are pre-split [card0 | card1] for contiguous DMA
  DiskBacking &backing() { return backing_; }
  const DiskBacking &backing() const { return backing_; }
  DirectReader &reader() { return reader_; }
  cpu::Arena &arena() { return arena_; }
  HostPool &host_pool() { return pool_; }
  void report_huge_pages(LoadInfo &info) const;

 private:
  struct Free {
    ze::Runtime &rt;
    void operator()(uint8_t *p) const noexcept;
  };
  using Allocation = std::unique_ptr<uint8_t, Free>;
  std::vector<Allocation> device_;
  HostPool pool_;
  cpu::Arena arena_;
  DirectReader reader_;
  DiskBacking backing_;
};

}  // namespace engine::nemochonk
