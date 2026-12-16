// Choose one terminal sibling for a greedy draft block. The verifier owns the path and its commit.
#pragma once

#include <cmath>
#include <span>

#include "api/model.h"

namespace engine {

struct TerminalFork {
  uint32_t depth;  // zero-based index in the draft, excluding the anchor
  int32_t token;
};

// Each row holds distinct candidates sorted by descending logit. The top token is the linear draft.
// Use its last row for a sibling only when the estimated probability of reaching the sibling is higher.
// DFlash gives marginal scores for all positions in one pass, so path products are estimates.
inline std::optional<TerminalFork> terminal_fork(std::span<const std::vector<Candidate>> rows) {
  if (rows.size() < 2 || rows.size() >= STEP_MAX_RUN) return {};
  double prefix = 1, best = 0;
  TerminalFork fork{};
  for (uint32_t j = 0; j < rows.size(); j++) {
    const auto &row = rows[j];
    if (row.empty()) return {};
    double sum = 0;
    for (const auto &c : row) sum += std::exp(double(c.logit) - row.front().logit);
    if (!std::isfinite(sum)) return {};
    prefix /= sum;
    // The final position has no primary row left if we spend it on a fork.
    if (j + 1 < rows.size() && row.size() >= 2) {
      const double score = prefix * std::exp(double(row[1].logit) - row.front().logit);
      if (score > best) {
        best = score;
        fork = {j, row[1].token};
      }
    }
  }
  if (best > prefix) return fork;
  return {};
}

}  // namespace engine
