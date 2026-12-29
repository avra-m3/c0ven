// Qwen layer placement and prompt transfers between consecutive card groups.
#include "models/shared/qwen-family/placement.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "models/shared/qwen-family/prompt_events.h"
#include "step.h"

namespace engine::qwen_family {

using namespace prompt_events;

bool Placement::place_groups(ze::Runtime &rt, ze::Library &lib, uint32_t layers, uint32_t attention,
                             uint64_t head_draft, const Options &opt) {
  layers_ = layers;
  attention_ = attention;
  p2p_mat_.assign(ncards_, std::vector<bool>(ncards_, false));
  if (ncards_ > 1) {
    const char *no_p2p = std::getenv("ENGINE_NO_P2P");
    if (no_p2p && *no_p2p && std::strcmp(no_p2p, "0") != 0) {
      std::fprintf(stderr, "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory\n");
    } else {
      for (uint32_t a = 0; a < ncards_; a++) {
        for (uint32_t b = a + 1; b < ncards_; b++) {
          std::string why;
          const bool ok = rt.peer_access(a, b, &lib, &why);
          p2p_mat_[a][b] = p2p_mat_[b][a] = ok;
          if (!ok)
            std::fprintf(stderr, "engine: no peer access between cards %u and %u (%s)\n", a, b, why.c_str());
        }
      }
    }
  }
  const auto widths = shared::configured_group_widths(ncards_, opt.ranks);
  card_vram_.resize(ncards_);
  for (uint32_t d = 0; d < ncards_; d++) card_vram_[d] = opt.card_memory(rt.cards()[d].memory, d);
  // A supplied mixed-size layout has already charged each rank for its layers.
  // Preserve its pairing; still use the measured link for each exchange.
  const bool pinned = std::any_of(opt.ranks.begin(), opt.ranks.end(), [](const Rank &r) { return r.ff != 0; });
  groups_ = shared::plan_groups(ncards_, card_vram_, pinned ? std::vector<std::vector<bool>>{} : p2p_mat_,
                                layers_, head_draft, widths, opt.ranks);
  if (pinned)
    for (auto &g : groups_) g.p2p = g.w == 2 && p2p_mat_[g.devs[0]][g.devs[1]];
  page_classes_ = page_classes_of(groups_);
  layer_group_.assign(layers_, 0);
  bool any_no_p2p_pair = false;
  for (const Group &g : groups_) {
    for (uint32_t l = g.l0; l < g.l1; l++) layer_group_[l] = g.g;
    if (g.w > 1 && !g.p2p) any_no_p2p_pair = true;
  }
  if (ngroups() > 1) {
    std::string desc;
    for (const Group &g : groups_) {
      if (!desc.empty()) desc += ", ";
      desc += "g" + std::to_string(g.g) + "[";
      for (uint32_t r = 0; r < g.w; r++) desc += (r ? "," : "") + std::to_string(g.devs[r]);
      desc += "] layers " + std::to_string(g.l0) + "-" + std::to_string(g.l1 - 1);
      if (g.w > 1) desc += g.p2p ? " (p2p)" : " (host)";
    }
    std::fprintf(stderr, "engine: %u cards in %u groups: %s\n", ncards_, ngroups(), desc.c_str());
  }
  return any_no_p2p_pair;
}

uint32_t Placement::pev_base() const {
  const uint32_t W = page_classes_, L = layers_;
  return 9 * L * W + 1 + attention_ * W + W + ncards_;
}

uint32_t Placement::pev_kv_tile(bool done, uint32_t attn, uint32_t run, uint32_t tile, uint32_t c) const {
  const uint32_t W = page_classes_;
  return pev_base() + 4 * attention_ * W +
         (((done ? 1u : 0u) * attention_ + attn) * PROMPT_MAX_RUNS + run) * kv_tiles_ * W + tile * W + c;
}

// kind kEx and kMix: (2 l + which, rank); kStaged, kFree, kRouted, kXg and kCpu: (layer, rank); kNgram: the one event
// the host signals when the chunk's n-gram rows are in; kLast: (0, rank); kHand: (0, sender physical card).
uint32_t Placement::pev(uint32_t kind, uint32_t layer, uint32_t c) const {
  const uint32_t W = page_classes_, L = layers_;
  const uint32_t mix = 4 * L * W + 1 + attention_ * W;
  if (kind >= kKvFlushReady) return pev_base() + (kind - kKvFlushReady) * attention_ * W + layer * W + c;
  if (kind == kEx) return layer * W + c;  // layer here is 2 l + which
  if (kind == kNgram) return 4 * L * W;
  if (kind == kIdx) return 4 * L * W + 1 + layer * W + c;  // layer here is the attention layer's index
  if (kind == kMix) return mix + layer * W + c;
  if (kind == kLast) return mix + 2 * L * W + c;
  if (kind == kRouted) return mix + 2 * L * W + W + layer * W + c;
  if (kind == kXg) return mix + 3 * L * W + W + layer * W + c;
  if (kind == kCpu) return mix + 4 * L * W + W + layer * W + c;
  if (kind == kHand) return mix + 5 * L * W + W + c;
  return 2 * L * W + (kind - 1) * L * W + layer * W + c;
}

// Each boundary carries the complete residual, in two disjoint halves if the sender splits rows.
// The first rank also publishes any draft taps, so both receivers wait for it.
void Placement::prompt_handoff(ze::List &L, ze::EventPool &events, const PromptBoundary &p) const {
  const auto &[g, c, T, r0, r1, threshold, stride, send, residual, host, targets] = p;
  const Group &src = groups_[g], &dst = groups_[g + 1];
  const bool split = T >= threshold && src.l1 > 1;
  const bool ss = split && src.p2p, ds = split && dst.p2p;
  const uint32_t writers = ss ? 2 : 1;
  const size_t off = r0 * stride, bytes = (r1 - r0) * stride * sizeof(float);
  bool direct = true;
  for (uint32_t i = 0; i < writers; i++)
    for (uint32_t j = 0; j < dst.w; j++)
      if ((!ss || !ds || i == j) && !peer_access(src.devs[i], dst.devs[j])) direct = false;
  auto ready = [&](uint32_t rank) { return events[pev(kHand, 0, src.devs[rank])]; };
  if (!send) {
    for (uint32_t i = 0; i < writers; i++) L.wait({ready(i)});
    if (!direct) L.copy(residual + off, host + off, bytes);
  } else if (c < writers) {
    if (!direct) {
      L.copy(host + off, residual + off, bytes, ready(c));
    } else {
      for (uint32_t j = 0; j < dst.w; j++) {
        if (ss && ds && j != c) continue;
        const size_t start = ds ? j * (T / 2) * stride : off;
        const size_t len = ds ? T / 2 * stride * sizeof(float) : bytes;
        L.copy(targets[j] + start, residual + start, len);
      }
      L.signal(ready(c));
    }
  }
}

}  // namespace engine::qwen_family
