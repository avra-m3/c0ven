// Choose one terminal sibling for a greedy draft block. The verifier owns the path and its commit.
#pragma once

#include <algorithm>
#include <cmath>
#include <span>

#include "api/model.h"

namespace engine {

struct TerminalFork {
  uint32_t depth;  // zero-based index in the draft, excluding the anchor
  int32_t token;
  bool append = false;  // use a spare row instead of replacing the tail
  double score = 0;  // estimated probability of the path through this sibling
};

// One writer's spare-row decision. A win adds one token, at the cost of widening every attempted window.
class SpareRowPrice {
 public:
  bool take(uint32_t rows, double score) const {
    if (rows >= STEP_MAX_RUN) return false;
    const auto &base = cost_[rows], &wide = cost_[rows + 1];
    const auto &b = bins_[bin(score)];
    const double chance = (16 * score + b.hits) / (16 + b.seen);
    // Start with the fixed policy until both widths have settled. A noisy reversal is not a free row.
    const double extra = wide.ms - base.ms;
    if (base.n < 4 || wide.n < 4 || extra <= 0) return chance >= 0.25;
    return chance * time_ > extra * tokens_;
  }

  void window(uint32_t rows, double ms, uint32_t tokens) {
    auto &c = cost_[rows];
    c.n = std::min(c.n + 1, 32u);
    c.ms += (ms - c.ms) / c.n;
    time_ = time_ * keep + ms;
    tokens_ = tokens_ * keep + tokens;
  }

  // The target pick reveals the outcome even if we declined the row. An earlier rejection is a miss.
  void observe(double score, bool hit) {
    auto &b = bins_[bin(score)];
    b.seen = b.seen * keep + 1;
    b.hits = b.hits * keep + hit;
  }

 private:
  static constexpr double keep = 63.0 / 64;
  static unsigned bin(double score) { return std::min(unsigned(score * 20), 9u); }
  struct Cost { double ms = 0; unsigned n = 0; } cost_[STEP_MAX_RUN + 1];
  struct Bin { double seen = 0, hits = 0; } bins_[10];
  double time_ = 0, tokens_ = 0;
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
      added = {j, row[1].token, true, score};
    }
  }
  if (best > prefix) return fork;
  if (extra > 0 && rows.size() + 1 < STEP_MAX_RUN) return added;
  return {};
}

}  // namespace engine
