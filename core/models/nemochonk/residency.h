// Single-card Nano text weights and packed routed experts.
#pragma once

#include <array>
#include <map>
#include <memory>

#include "cpu/arena.h"
#include "cpu/experts.h"
#include "load/direct.h"
#include "models/nemochonk/weights.h"

namespace engine::ze {
class Runtime;
}

namespace engine::nemochonk {

struct LayerPlan {
  uint32_t layer, gpu, host, disk;
  // GPU slots first, then arena and disk. Empty means ascending IDs for load-only tests.
  std::vector<uint32_t> order = {};
};

enum class Tier { gpu, host, disk };

struct ResidentExpert {
  uint32_t layer, id;
  Tier tier;
  uint8_t *data;  // null for disk, otherwise the four parts without gaps
  std::array<DiskSpan, 4> spans;  // W1 codes, W1 scales, W2 codes, W2 scales
  uint32_t slot = UINT32_MAX;  // packed GPU cache slot, absent on host and disk

  // Borrow the original planes until compute_many returns. Keep the arena or this expert's lease alive.
  ExpertWeights cpu_weights(const DiskBacking::Lease *lease = nullptr) const;
};

std::array<DiskSpan, 4> expert_spans(const Weights &weights, uint32_t layer, uint32_t id);

class Residency {
 public:
  // rt must outlive this object. The weights and plan are borrowed only during loading.
  Residency(ze::Runtime &rt, const Weights &w, const std::vector<LayerPlan> &plan);

  std::vector<ResidentExpert> experts;  // [plan row][expert ID], independent of cache slot
  std::map<std::string, uint8_t *> trunk;
  DiskBacking &backing() { return backing_; }
  DirectReader &reader() { return reader_; }
  cpu::Arena &arena() { return arena_; }

 private:
  struct Free {
    ze::Runtime &rt;
    void operator()(uint8_t *p) const noexcept;
  };
  using Allocation = std::unique_ptr<uint8_t, Free>;
  std::vector<Allocation> device_;
  cpu::Arena arena_;
  DirectReader reader_;
  DiskBacking backing_;
};

}  // namespace engine::nemochonk
