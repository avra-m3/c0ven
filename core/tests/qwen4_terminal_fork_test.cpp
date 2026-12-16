// Compare a terminal sibling replay with a clean window on a second slot. Only the selected path may
// reach the recurrent state, n-gram history, KV read by later rows or the next DFlash block.
#include "api/terminal_fork.h"
#include "models/qwen4/model.h"
#include "test_util.h"

using namespace engine;
using qwen4::DfBlock;

namespace {

using Rows = std::vector<std::vector<Candidate>>;

void same(const Rows &a, const Rows &b) {
  EXPECT(a.size() == b.size(), "different row counts");
  for (size_t i = 0; i < a.size(); i++) {
    EXPECT(!a[i].empty() && a[i].size() == b[i].size(), "different candidate counts");
    for (size_t j = 0; j < a[i].size(); j++)
      EXPECT(a[i][j].token == b[i][j].token && a[i][j].logit == b[i][j].logit,
             "different candidate at row %zu rank %zu", i, j);
  }
}

Rows start(qwen4::Model &model, uint32_t slot, StepIn &anchor) {
  model.reset_slot(slot);
  model.df_start(slot, 0);
  const StepIn first{slot, 0, 10};
  const auto out = model.step(&first, 1);
  anchor = row_after(first, out.at(0).at(0).token);
  const DfBlock block{slot, anchor.pos, anchor.token, STEP_MAX_RUN};
  return model.df_pass(&first, 1, &block, 1).at(0);
}

void check(qwen4::Model &model, uint32_t depth) {
  StepIn anchor{}, ref{};
  auto drafts = start(model, 0, anchor);
  same(drafts, start(model, 1, ref));
  EXPECT(anchor.token == ref.token, "different anchors");

  // Force a reachable fork independent of the weights: retain the target's greedy prefix, then rank
  // its actual next token second. Leave real draft rows after that position to write rejected KV.
  std::vector<StepIn> clean{ref};
  for (uint32_t j = 0; j <= depth; j++) {
    auto target = model.step(clean.data(), (uint32_t)clean.size(), true);
    const auto &pick = target.back();
    drafts.at(j) = {{pick.at(0).token, 0}};
    if (j == depth) drafts[j].insert(drafts[j].begin(), {pick.at(1).token, 0});
    clean.push_back(row_after(clean.back(), pick.at(0).token));
  }
  const auto leaf = terminal_fork(drafts);
  EXPECT(leaf && leaf->depth == depth, "expected a terminal fork");
  std::vector<StepIn> primary{anchor};
  for (size_t j = 0; j + 1 < drafts.size(); j++)
    primary.push_back(row_after(primary.back(), drafts[j].at(0).token));
  auto out = model.step(primary.data(), (uint32_t)primary.size(), true);
  size_t hit = 0;
  while (hit + 1 < primary.size() && out.at(hit).at(0).token == primary[hit + 1].token) hit++;
  EXPECT(hit == leaf->depth && out.at(hit).at(0).token == leaf->token, "sibling was not selected");

  // Window steps defer recurrent updates until commit but write KV in place. Replay through the
  // corrected row before commit, so its KV and features replace the rejected row's.
  primary.resize(hit + 1);
  primary.push_back(row_after(primary.back(), leaf->token));
  const auto accept = [&](const std::vector<StepIn> &rows) {
    const auto n = (uint32_t)rows.size();
    const auto &first = rows.front();
    auto scores = model.step(rows.data(), n, true);
    model.commit(first.slot, first.pos, n);
    StepIn next = row_after(rows.back(), scores.back().at(0).token);
    const DfBlock block{first.slot, next.pos, next.token, STEP_MAX_RUN};
    auto proposed = model.df_pass(rows.data(), n, &block, 1).at(0);
    for (unsigned j = 0; j < STEP_MAX_RUN; j++) {
      auto follow = model.step(&next, 1);
      next = row_after(next, follow.at(0).at(0).token);
      scores.push_back(follow.front());
    }
    return std::pair{scores, proposed};
  };
  const auto want = accept(clean);
  const auto got = accept(primary);
  same(want.first, got.first);
  same(want.second, got.second);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  const char *path = std::getenv("QWEN4_35B_GGUF"), *dir = std::getenv("QWEN4_DFLASH_DIR");
  if (!path || !dir || !qwen4::is_dflash_dir(dir)) return test::skip("set QWEN4_35B_GGUF and QWEN4_DFLASH_DIR");
  Options opt;
  opt.draft_dir = dir;
  opt.max_ctx = 256;
  opt.slots = 2;
  opt.prompt_chunk = 64;
  opt.hugetlb_arena = true;
  opt.rare_on_cpu = false;
  qwen4::Model model(path, opt);
  check(model, 0);
  check(model, 2);
}
