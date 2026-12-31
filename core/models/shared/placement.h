// Shared GPU group discovery, P2P probing, and topology logging for multi-card models.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "api/model.h"
#include "models/shared/groups.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace engine::shared {

inline std::vector<Group> discover_groups(ze::Runtime &rt, ze::Library *lib, uint32_t layers, uint64_t head_draft,
                                          const Options &opt, std::vector<uint64_t> *vram_out = nullptr,
                                          std::vector<std::vector<bool>> *p2p_out = nullptr) {
  const uint32_t ncards = rt.ncards();
  std::vector<std::vector<bool>> p2p(ncards, std::vector<bool>(ncards, false));
  if (lib && ncards > 1) {
    const char *no_p2p = std::getenv("ENGINE_NO_P2P");
    if (no_p2p && *no_p2p && std::strcmp(no_p2p, "0") != 0) {
      std::fprintf(stderr, "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory\n");
    } else {
      for (uint32_t a = 0; a < ncards; a++) {
        for (uint32_t b = a + 1; b < ncards; b++) {
          std::string why;
          const bool ok = rt.peer_access(a, b, lib, &why);
          p2p[a][b] = p2p[b][a] = ok;
          if (!ok)
            std::fprintf(stderr, "engine: no peer access between cards %u and %u (%s)\n", a, b, why.c_str());
        }
      }
    }
  }
  const auto widths = configured_group_widths(ncards, opt.ranks);
  std::vector<uint64_t> vram(ncards);
  for (uint32_t d = 0; d < ncards; d++) vram[d] = opt.card_memory(rt.cards()[d].memory, d);
  // A supplied mixed-size layout has already charged each rank for its layers.
  // Preserve its pairing; still use the measured link for each exchange.
  const bool pinned = std::any_of(opt.ranks.begin(), opt.ranks.end(), [](const Rank &r) { return r.ff != 0; });
  auto groups = plan_groups(ncards, vram, pinned || !lib ? std::vector<std::vector<bool>>{} : p2p, layers, head_draft,
                            widths, opt.ranks);
  if (pinned && lib)
    for (auto &g : groups) g.p2p = g.w == 2 && p2p[g.devs[0]][g.devs[1]];
  if (groups.size() > 1) {
    std::string desc;
    for (const Group &g : groups) {
      if (!desc.empty()) desc += ", ";
      desc += "g" + std::to_string(g.g) + "[";
      for (uint32_t r = 0; r < g.w; r++) desc += (r ? "," : "") + std::to_string(g.devs[r]);
      desc += "] layers " + std::to_string(g.l0) + "-" + std::to_string(g.l1 - 1);
      if (g.w > 1 && lib) desc += g.p2p ? " (p2p)" : " (host)";
    }
    std::fprintf(stderr, "engine: %u cards in %zu groups: %s\n", ncards, groups.size(), desc.c_str());
  }
  if (vram_out) *vram_out = std::move(vram);
  if (p2p_out) *p2p_out = std::move(p2p);
  return groups;
}

}  // namespace engine::shared
