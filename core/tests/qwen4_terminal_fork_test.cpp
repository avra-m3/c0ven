// Compare a fused terminal sibling or replay with a clean window on a second slot. Only the selected path may
// reach the recurrent state, n-gram history, KV read by later rows or the next DFlash block.
#include "api/terminal_fork.h"
#include "models/qwen4/model.h"
#include "test_util.h"

using namespace engine;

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

// Pass the entire producing window, including rejected rows, through the engine's context validation.
Rows propose(qwen4::Model &model, std::span<const StepIn> rows, uint32_t accepted, const StepIn &next) {
  struct Capture : ProposalSampler {
    Rows logits;
    int32_t pick(uint32_t, uint32_t, const std::vector<Candidate> &row) override {
      logits.push_back(row);
      return row.at(0).token;
    }
  } capture;
  const DraftSequence seq{next.slot, 1};
  const ConfirmedRun run{seq, 0, accepted, next.token};
  const DraftRequest request{seq, next.pos, next.token, STEP_MAX_RUN - 1};
  model.drafter()->advance({RowSource::decode, 0, rows}, {&run, 1}, {&request, 1}, capture);
  return capture.logits;
}

Rows start(qwen4::Model &model, uint32_t slot, StepIn &anchor) {
  model.reset_slot(slot);
  model.drafter()->reset({slot, 1}, 0);
  const StepIn first{slot, 0, 10};
  const auto out = model.step(&first, 1);
  anchor = row_after(first, out.at(0).at(0).token);
  return propose(model, {&first, 1}, 1, anchor);
}

void check(qwen4::Model &model, uint32_t depth, uint32_t back = 0, bool keep_primary = false) {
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
  const uint32_t chosen = depth + 1;
  if (back) {
    primary.resize(chosen + back);
    StepIn side = row_after(primary[depth], leaf->token);
    if (keep_primary) std::swap(side.token, primary[chosen].token);
    side.pos += back;
    side.fork_back = back;
    primary.push_back(side);
  }
  auto out = model.step(primary.data(), (uint32_t)primary.size(), true);
  EXPECT(out[depth][0].token == leaf->token, "unexpected target token");
  if (back && !keep_primary) {
    model.promote_terminal();
    out[chosen] = out.back();
  }
  primary[chosen] = row_after(primary[depth], leaf->token);
  out.resize(chosen + 1);
  if (!back) {
    primary.resize(chosen + 1);
    out = model.step(primary.data(), (uint32_t)primary.size(), true);
  }
  const auto accept = [&](const std::vector<StepIn> &rows, Rows scores) {
    const auto n = (uint32_t)scores.size();
    const auto &first = rows.front();
    model.commit(first.slot, first.pos, n);
    StepIn next = row_after(rows[n - 1], scores.back().at(0).token);
    auto proposed = propose(model, rows, n, next);
    for (unsigned j = 0; j < STEP_MAX_RUN; j++) {
      auto follow = model.step(&next, 1);
      next = row_after(next, follow.at(0).at(0).token);
      scores.push_back(follow.front());
    }
    return std::pair{scores, proposed};
  };
  const auto got = accept(primary, std::move(out));
  const auto want = accept(clean, model.step(clean.data(), (uint32_t)clean.size(), true));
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
  if (model.terminal_forks()) {
    for (bool keep : {false, true}) {
      check(model, 0, 1, keep);
      for (uint32_t back : {1u, 2u, 3u}) check(model, 2, back, keep);
    }
  }
}
