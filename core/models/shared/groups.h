// Asymmetric layer groups of width 1 or 2 for decoder models: topology-aware pairing and weighted layer ranges.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "api/model.h"

namespace engine::shared {

struct Group {
  uint32_t g = 0;                  // group index 0 .. ngroups - 1
  uint32_t w = 1;                  // width: 1 or 2 cards
  std::array<uint32_t, 2> devs{};  // physical card indices: devs[0 .. w - 1]
  uint32_t l0 = 0, l1 = 0;         // layers [l0, l1) held by this group
  bool p2p = false;                // w == 2 and both cards have direct peer access
  uint32_t ff_cut = 0, key_cut = 0, head_cut = 0;  // first rank's width, zero for equal
};

struct Range {
  uint32_t first, size;
};

// Half-open local slice, including the single-rank case. Throws on a missing rank or illegal cut.
Range rank_range(uint32_t total, uint32_t width, uint32_t rank, uint32_t cut = 0);

// Validate both sides of each coupled cut. A zero dimension has no such projection.
void bind_ranges(std::vector<Group> &groups, std::span<const Rank> ranks, uint32_t hidden,
                 uint32_t tile, uint32_t keys = 0, uint32_t vocab = 0);

// Parse ENGINE_GROUPS (e.g. "2,1" or "1,1") into widths of 1 or 2 summing to ncards.
// Returns an empty vector when spec is empty; throws on invalid syntax, widths, or sum.
std::vector<uint32_t> parse_group_widths(const std::string &spec, uint32_t ncards);

// Default group widths for ncards >= 1: pairs of 2 plus at most one single of 1.
std::vector<uint32_t> default_group_widths(uint32_t ncards);

// Explicit groups, otherwise ENGINE_GROUPS or defaults. Reject invalid overrides before allocating device memory.
std::vector<uint32_t> configured_group_widths(uint32_t ncards, std::span<const Rank> ranks = {});

// Plan groups for ncards with per-card VRAM, symmetric pairwise P2P matrix, total layer count, and
// head/draft overhead bytes subtracted from the last group's weight. Empty widths uses default_group_widths.
std::vector<Group> plan_groups(uint32_t ncards, const std::vector<uint64_t> &vram,
                               const std::vector<std::vector<bool>> &p2p, uint32_t nlayers,
                               uint64_t head_draft_bytes = 0, const std::vector<uint32_t> &widths = {},
                               std::span<const Rank> ranks = {});

// Maximum width across groups (1 or 2): the KV page pool's class count.
uint32_t page_classes_of(const std::vector<Group> &groups);

// Identifies the card order, widths and layer ranges that determine the bytes in a saved checkpoint.
uint64_t checkpoint_layout_of(const std::vector<Group> &groups);

}  // namespace engine::shared
