// Choose one terminal sibling for a greedy draft block. The verifier owns the path and its commit.
#pragma once

#include <cmath>
#include <span>

#include "api/model.h"

namespace engine {

struct TerminalFork {
  uint32_t depth;  // zero-based index in the draft, excluding the anchor
  int32_t token;
  bool append = false;  // use a spare row instead of replacing the tail
};

// Each row holds distinct candidates sorted by descending logit. The top token is the linear draft.
// With an anchor, rank only siblings that share a page with their scratch cell.
// DFlash gives marginal scores for all positions in one pass, so path products are estimates.
inline std::optional<TerminalFork> terminal_fork(
    std::span<const std::vector<Candidate>> rows, std::optional<uint32_t> anchor = {}, bool spare = false) {
  if (rows.empty() || rows.size() >= STEP_MAX_RUN) return {};
  double prefix = 1, best = 0, extra = 0;
  TerminalFork fork{}, added{};
  const auto same_page = [&](size_t depth, size_t scratch) {
    return !anchor || (*anchor + depth + 1) / KV_PAGE_CELLS == (*anchor + scratch) / KV_PAGE_CELLS;
  };
  for (uint32_t j = 0; j < rows.size(); j++) {
    const auto &row = rows[j];
    if (row.empty()) return {};
    double sum = 0;
    for (const auto &c : row) sum += std::exp(double(c.logit) - row.front().logit);
    if (!std::isfinite(sum)) return {};
    prefix /= sum;
    if (row.size() < 2) continue;
    const double score = prefix * std::exp(double(row[1].logit) - row.front().logit);
    if (j + 1 < rows.size() && same_page(j, rows.size()) && score > best) {
      best = score;
      fork = {j, row[1].token};
    }
    if (spare && same_page(j, rows.size() + 1) && score > extra) {
      extra = score;
      added = {j, row[1].token, true};
    }
  }
  if (best > prefix) return fork;
  // An extra target row must pay its own cost even if the primary wins.
  if (extra >= 0.25 && rows.size() + 1 < STEP_MAX_RUN) return added;
  return {};
}

}  // namespace engine
