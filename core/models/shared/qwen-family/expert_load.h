// The gate, up and down matrices of a Qwen expert and the group's cache slots.
#pragma once

#include <memory>
#include <vector>

#include "cpu/experts.h"
#include "load/direct.h"
#include "load/gguf.h"
#include "ze/ze.h"

namespace engine::qwen_family {

struct HostLayer {
  ExpertShape shape;
  std::vector<int32_t> slot_of;              // expert -> slot on the cards, or -1
  std::vector<int32_t> stage_of;             // expert -> its slot in the prompt path's staging, or -1
  std::vector<uint32_t> uncached;            // the experts not on the cards, in staging order
  std::vector<ExpertWeights> weights;        // expert -> its matrices in the arena (misses only)
  std::vector<uint8_t *> arena;              // one host allocation per expert not cached: gate, up, down
  std::vector<uint8_t *> pieces;             // staging position -> its piece, for every expert the cards may leave out
  uint64_t gate_bytes = 0, down_bytes = 0;   // one expert's gate (or up) matrix and its down matrix in the file
  uint64_t gate_row_bytes = 0;
  uint32_t down_parts = 1;                   // down in the arena as one region per card (write_down)
  // An expert in the staging buffer of a card: its half of gate's rows, then of up's, then its region of down.
  uint64_t stg_up_off = 0, stg_down_off = 0, stg_bytes = 0;
};

struct ExpertCache {
  uint32_t gu_type = 0, down_type = 0;
  uint8_t *cache = nullptr;
  uint64_t slot_bytes = 0, up_off = 0, down_off = 0;
  int32_t *slot_map = nullptr;
};

struct ExpertRank {
  ExpertCache *cache;
  ze::List *upload;
};

struct ExpertLayer {
  HostLayer *host;
  uint32_t cached;
  std::vector<ExpertRank> ranks;
};

std::vector<uint64_t> read_routing_profile(const std::string &path, uint32_t layers, uint32_t experts);

// Each layer's ranks share its experts equally. On wake the arena already contains the uncached weights.
void pack_experts(DirectReader &reader, Pool &pool, const GgufModel &file, const std::vector<ExpertLayer> &layers,
                  uint32_t width, uint32_t embedding, bool first);

}  // namespace engine::qwen_family
