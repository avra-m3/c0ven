// Topology-aware pairing and weighted layer apportionment for decoder models (groups.h).
#include "models/shared/groups.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::shared {

namespace {

uint64_t abs_diff(uint64_t a, uint64_t b) { return a >= b ? a - b : b - a; }

bool has_p2p(const std::vector<std::vector<bool>> &p2p, uint32_t a, uint32_t b) {
  return a < p2p.size() && b < p2p[a].size() && b < p2p.size() && a < p2p[b].size() && p2p[a][b] && p2p[b][a];
}

struct Pairing {
  uint32_t p2p_pairs = 0;
  uint64_t imbalance = std::numeric_limits<uint64_t>::max();
  std::vector<std::pair<uint32_t, uint32_t>> pairs;
  bool found = false;
};

// Maximize P2P pairs, then minimize VRAM imbalance. Pair the lowest free card before
// leaving it single: this visits pairings in card order and keeps the first tie.
void search_pairs(uint32_t free, uint32_t need,
                  const std::vector<uint64_t> &vram, const std::vector<std::vector<bool>> &p2p,
                  std::vector<std::pair<uint32_t, uint32_t>> &cur, uint32_t cur_p2p, uint64_t cur_imb,
                  Pairing &best) {
  if (cur.size() == need) {
    if (!best.found || cur_p2p > best.p2p_pairs || (cur_p2p == best.p2p_pairs && cur_imb < best.imbalance)) {
      best.found = true;
      best.p2p_pairs = cur_p2p;
      best.imbalance = cur_imb;
      best.pairs = cur;
    }
    return;
  }
  const uint32_t remaining = need - static_cast<uint32_t>(cur.size());
  const auto available = static_cast<uint32_t>(std::popcount(free));
  if (available < 2 * remaining || cur_p2p + remaining < best.p2p_pairs) return;

  const auto a = static_cast<uint32_t>(std::countr_zero(free));
  free &= ~(1u << a);
  for (uint32_t b = a + 1; b < vram.size(); b++) {
    if (!(free & (1u << b))) continue;
    cur.emplace_back(a, b);
    search_pairs(free & ~(1u << b), need, vram, p2p, cur, cur_p2p + has_p2p(p2p, a, b),
                 cur_imb + abs_diff(vram[a], vram[b]), best);
    cur.pop_back();
  }
  if (available > 2 * remaining) search_pairs(free, need, vram, p2p, cur, cur_p2p, cur_imb, best);
}

}  // namespace

std::vector<uint32_t> parse_group_widths(const std::string &spec, uint32_t ncards) {
  std::vector<uint32_t> out;
  if (spec.empty()) return out;
  uint32_t sum = 0;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string::npos) comma = spec.size();
    size_t b = pos, e = comma;
    while (b < e && std::isspace(static_cast<unsigned char>(spec[b]))) b++;
    while (e > b && std::isspace(static_cast<unsigned char>(spec[e - 1]))) e--;
    if (b == e) throw std::runtime_error("ENGINE_GROUPS: empty width in \"" + spec + "\"");
    uint32_t w = 0;
    for (size_t i = b; i < e; i++) {
      if (!std::isdigit(static_cast<unsigned char>(spec[i])))
        throw std::runtime_error("ENGINE_GROUPS: bad width in \"" + spec + "\"");
      w = w * 10 + static_cast<uint32_t>(spec[i] - '0');
    }
    if (w != 1 && w != 2)
      throw std::runtime_error("ENGINE_GROUPS: width " + std::to_string(w) + " is not 1 or 2");
    out.push_back(w);
    sum += w;
    pos = comma == spec.size() ? spec.size() : comma + 1;
  }
  if (sum != ncards)
    throw std::runtime_error("ENGINE_GROUPS=\"" + spec + "\" sums to " + std::to_string(sum) + ", not " +
                             std::to_string(ncards) + " cards");
  return out;
}

std::vector<uint32_t> configured_group_widths(uint32_t ncards) {
  if (const char *s = std::getenv("ENGINE_GROUPS"); s && *s) return parse_group_widths(s, ncards);
  return default_group_widths(ncards);
}

std::vector<uint32_t> default_group_widths(uint32_t ncards) {
  std::vector<uint32_t> out(ncards / 2, 2);
  if (ncards % 2) out.push_back(1);
  return out;
}

std::vector<Group> plan_groups(uint32_t ncards, const std::vector<uint64_t> &vram,
                               const std::vector<std::vector<bool>> &p2p, uint32_t nlayers,
                               uint64_t head_draft_bytes, const std::vector<uint32_t> &widths_in) {
  if (ncards == 0 || ncards > 8)
    throw std::runtime_error("plan_groups: card count " + std::to_string(ncards) + " out of range 1..8");
  const std::vector<uint32_t> widths = widths_in.empty() ? default_group_widths(ncards) : widths_in;
  uint32_t sum_w = 0, npairs = 0;
  for (uint32_t w : widths) {
    if (w != 1 && w != 2) throw std::runtime_error("plan_groups: group width must be 1 or 2");
    sum_w += w;
    if (w == 2) npairs++;
  }
  if (sum_w != ncards) throw std::runtime_error("plan_groups: widths do not sum to ncards");
  if (nlayers < widths.size()) throw std::runtime_error("plan_groups: fewer layers than groups");

  std::vector<uint64_t> mem(ncards, 0);
  bool have_mem = vram.size() >= ncards;
  for (uint32_t i = 0; i < ncards && have_mem; i++) {
    mem[i] = vram[i];
    if (mem[i] == 0) have_mem = false;
  }
  if (!have_mem) std::fill(mem.begin(), mem.end(), 1);

  Pairing best;
  std::vector<std::pair<uint32_t, uint32_t>> cur;
  search_pairs((1u << ncards) - 1u, npairs, mem, p2p, cur, 0, 0, best);

  uint32_t used_mask = 0;
  for (const auto &[a, b] : best.pairs) used_mask |= (1u << a) | (1u << b);
  std::vector<uint32_t> singles;
  for (uint32_t i = 0; i < ncards; i++)
    if (!(used_mask & (1u << i))) singles.push_back(i);

  const uint32_t ng = static_cast<uint32_t>(widths.size());
  std::vector<Group> groups(ng);
  std::vector<uint64_t> weight(ng);
  size_t pi = 0, si = 0;
  for (uint32_t g = 0; g < ng; g++) {
    Group &group = groups[g];
    group.g = g;
    group.w = widths[g];
    if (group.w == 2) {
      const auto [a, b] = best.pairs[pi++];
      group.devs = {a, b};
      group.p2p = has_p2p(p2p, a, b);
      weight[g] = 2 * std::min(mem[a], mem[b]);
    } else {
      const uint32_t a = singles[si++];
      group.devs = {a, a};
      weight[g] = mem[a];
    }
  }

  // Hamilton apportionment by usable VRAM, after the last group's head and draft.
  if (have_mem && head_draft_bytes > 0 && ng > 1) {
    uint64_t &last = weight[ng - 1];
    last = last > head_draft_bytes ? last - head_draft_bytes : std::max<uint64_t>(1, last / 4);
  }
  __uint128_t total_w = 0;
  for (uint64_t w : weight) total_w += w;

  std::vector<uint32_t> counts(ng, 0);
  std::vector<__uint128_t> rems(ng, 0);
  uint32_t assigned = 0;
  for (uint32_t g = 0; g < ng; g++) {
    const __uint128_t num = static_cast<__uint128_t>(nlayers) * weight[g];
    counts[g] = static_cast<uint32_t>(num / total_w);
    rems[g] = num % total_w;
    if (counts[g] == 0) {
      counts[g] = 1;
      rems[g] = 0;
    }
    assigned += counts[g];
  }
  while (assigned < nlayers) {
    uint32_t pick = 0;
    for (uint32_t g = 1; g < ng; g++)
      if (rems[g] > rems[pick]) pick = g;
    counts[pick]++;
    rems[pick] = 0;
    assigned++;
  }
  while (assigned > nlayers) {
    uint32_t pick = ng;
    for (uint32_t g = 0; g < ng; g++)
      if (counts[g] > 1 && (pick == ng || rems[g] < rems[pick])) pick = g;
    counts[pick]--;
    rems[pick] = total_w;
    assigned--;
  }

  uint32_t l = 0;
  for (uint32_t g = 0; g < ng; g++) {
    groups[g].l0 = l;
    l += counts[g];
    groups[g].l1 = l;
  }
  return groups;
}

uint32_t page_classes_of(const std::vector<Group> &groups) {
  uint32_t m = 1;
  for (const Group &g : groups) m = std::max(m, g.w);
  return m;
}

uint64_t checkpoint_layout_of(const std::vector<Group> &groups) {
  // FNV-1a over little-endian words: the disk key must survive restarts and compiler changes.
  uint64_t hash = 14695981039346656037ull;
  auto mix = [&](uint32_t x) {
    for (uint32_t i = 0; i < 4; i++, x >>= 8) hash = (hash ^ (x & 255u)) * 1099511628211ull;
  };
  for (const Group &g : groups) {
    mix(g.w);
    mix(g.l0);
    mix(g.l1);
    for (uint32_t r = 0; r < g.w; r++) mix(g.devs[r]);
  }
  return hash;
}

}  // namespace engine::shared
