// Device topology, layer ownership and prompt events shared by the Qwen decoders.
#pragma once

#include "api/model.h"
#include "models/shared/groups.h"
#include "ze/ze.h"

namespace engine::qwen_family {

using shared::Group;

struct PromptBoundary {
  uint32_t group, rank;  // source group, local rank on the sending or receiving side
  uint32_t rows, begin, end, split_threshold;
  size_t row_floats;
  bool send;
  float *residual, *host;
  std::array<float *, 2> targets;  // direct destinations on send
};

class Placement {
 protected:
  // Returns true if a pair needs pinned memory for exchanges.
  bool place_groups(ze::Runtime &rt, ze::Library &lib, uint32_t layers, uint32_t attention,
                    uint64_t head_draft, const Options &opt);
  void prompt_handoff(ze::List &list, ze::EventPool &events, const PromptBoundary &boundary) const;
  uint32_t pev(uint32_t kind, uint32_t layer, uint32_t c) const;
  uint32_t pev_base() const;
  uint32_t pev_kv_tile(bool done, uint32_t attn, uint32_t run, uint32_t tile, uint32_t c) const;
  uint32_t ngroups() const { return static_cast<uint32_t>(groups_.size()); }
  uint32_t group_width(uint32_t g) const { return groups_[g].w; }
  uint32_t last_width() const { return groups_.back().w; }
  bool peer_access(uint32_t a, uint32_t b) const {
    return a < p2p_mat_.size() && b < p2p_mat_[a].size() && p2p_mat_[a][b];
  }

  uint32_t ncards_ = 1;
  uint32_t page_classes_ = 1;               // max group width (1 or 2): KV page pool class count
  std::vector<uint64_t> card_vram_;         // capped before placement and expert budgeting
  std::vector<Group> groups_;               // asymmetric layer groups of width 1 or 2
  std::vector<uint32_t> layer_group_;       // layer -> group index
  std::vector<std::vector<bool>> p2p_mat_;  // [a][b]: direct peer access between physical cards a and b
  uint32_t kv_tiles_ = 0;

 private:
  uint32_t layers_ = 0, attention_ = 0;
};

}  // namespace engine::qwen_family
