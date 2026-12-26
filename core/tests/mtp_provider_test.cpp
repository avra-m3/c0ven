// Host proof of the MTP adapter, original source rows, request order and slot incarnation.
#include <cstdio>
#include <stdexcept>

#include "models/qwen4exp/layout.h"
#include "models/shared/mtp_drafter.h"
#include "mtp_provider_case.h"

using namespace engine;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F>
void refused(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid input was accepted");
}

struct Passes : shared::MtpPasses {
  std::array<int32_t, 6> residual{};
  std::array<int32_t, STEP_MAX_ROWS> prior{};
  std::vector<uint32_t> original, kept, widths;
  bool empty = false, empty_chain = false, fault = false;
  uint32_t first = 0, slot_end = UINT32_MAX;

  void mtp_start(uint32_t, uint32_t pos) override { first = pos; }
  uint32_t mtp_end(uint32_t) override { return slot_end; }
  std::vector<Candidate> scores(int32_t id) {
    if (empty) return {};
    return {{id % 32, 0.3f}, {(id + 1) % 32, 0.1f}};
  }
  auto mtp_catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep, const uint32_t *from) {
    if (fault) throw std::runtime_error("device fault");
    original.assign(from, from + n);
    kept = keep;
    std::vector<std::vector<Candidate>> out;
    for (uint32_t k : keep) {
      prior[out.size()] = residual.at(from[k]) + rows[k].token;
      out.push_back(scores(prior[out.size()]));
    }
    return out;
  }
  shared::MtpScores mtp_target_rows(RowSource, const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                    const uint32_t *from) override {
    return mtp_catchup(rows, n, keep, from);
  }
  shared::MtpScores mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *from) override {
    widths.push_back(n);
    auto old = prior;
    std::vector<std::vector<Candidate>> out;
    for (uint32_t r = 0; r < n; r++) {
      prior[r] = old.at(from[r]) + rows[r].token + (int32_t)rows[r].pos;
      out.push_back(empty_chain ? std::vector<Candidate>{} : scores(prior[r]));
    }
    return out;
  }
  auto mtp_draft(uint32_t slot, uint32_t pos, int32_t token, uint32_t src) {
    StepIn row{slot, pos, token};
    return mtp_drafts(&row, 1, &src).at(0);
  }
};

}  // namespace

int main() {
  uint64_t map = 0;
  for (uint32_t i = 0; i < 16; i++) map |= q_mtp_pack_row(i, 15 - i);
  for (uint32_t i = 0; i < 16; i++)
    check(q_mtp_source((uint32_t)map, (uint32_t)(map >> 32), i) == 15 - i, "wide MTP source map");

  std::array<PromptPlan, 1 + PROMPT_MAX_RUNS> prompt{};
  prompt[1] = {.n = 12, .pos0 = 30, .slot = 0, .row0 = 5};
  prompt[2] = {.n = 3, .pos0 = 0, .slot = 1, .row0 = 17};
  auto prompt_row = [&](uint32_t slot, uint32_t pos, uint32_t from) {
    StepIn row{slot, pos, 1};
    shared::check_mtp_prompt_rows(prompt.data(), &row, 1, &from);
  };
  refused([&] { prompt_row(0, 33, 8); });  // the last row not shared with the peer
  prompt_row(0, 34, 9);
  prompt_row(0, 41, 16);
  prompt_row(1, 0, 17);
  refused([&] { prompt_row(1, 42, 17); });
  refused([&] { prompt_row(0, 42, 17); });

  Passes passes;
  shared::MtpDrafter provider(passes, 2, 32, 64);
  check(!provider.proposes_from_history(), "MTP needs the final input residual for the anchor");
  check(!provider.adaptive_block_depth(), "MTP runs a pass per token, not a single block");
  auto prepare = [&](const auto &) {
    passes.residual = {2, 110, 220, 330, 5, 6};
    passes.widths.clear();
  };
  test::compare_mtp(passes, provider, prepare, 0, 2);
  check(passes.original == std::vector<uint32_t>{0, 4, 5} && passes.kept == std::vector<uint32_t>{2, 0}, "confirmed rows");
  check(passes.widths == std::vector<uint32_t>{2, 1}, "one pass per live depth");
  test::compare_mtp(passes, provider, prepare, 1, 2);
  test::compare_mtp(passes, provider, prepare, 0, 0);
  passes.empty = true;
  test::compare_mtp(passes, provider, prepare, 0, 2);
  passes.empty = false;
  passes.empty_chain = true;
  test::compare_mtp(passes, provider, prepare, 0.01, 2);
  passes.empty_chain = false;

  const DraftSequence seq{0, 4};
  provider.reset(seq, 2);
  std::array<DraftSampling, 1> settings{};
  SampleProposals sampler(settings, 0.5);
  std::array<StepIn, 1> rows{{{0, 2, 3}}};
  std::array<ConfirmedRun, 1> run{{{seq, 5, 1, 4}}};
  std::array<DraftRequest, 1> request{{{seq, 3, 4, 1}}};
  const TargetRows view{RowSource::prompt, 5, rows};
  refused([&] { provider.advance({RowSource::prompt, 4, rows}, run, {}, sampler); });
  refused([&] { provider.advance({}, {}, request, sampler); });
  check(provider.advance(view, run, {}, sampler).empty() && passes.kept.empty(), "context only launches no head");
  refused([&] { provider.advance(view, run, {}, sampler); });
  const auto out = provider.advance({}, {}, request, sampler);
  check(out.at(0).tokens.empty() && out.at(0).stop == ProposalStop::unavailable, "expired residual reused");
  request[0].anchor = 5;
  refused([&] { provider.advance({}, {}, request, sampler); });
  provider.release(seq);
  refused([&] { provider.advance({}, {}, request, sampler); });
  provider.reset({0, 5}, 2);
  refused([&] { provider.release(seq); });
  refused([&] { provider.reset(seq, 2); });
  run[0].sequence = {0, 5};
  // Terminal-only prompt policy and per-slot context end (as used by Nano).
  {
    Passes terminal_passes;
    terminal_passes.residual = {2, 110, 220, 330, 5, 6};
    terminal_passes.slot_end = 7;  // allows anchor_pos=5 -> pos 6, then stops because pos+1==7
    shared::MtpPolicy policy{};
    policy.default_tokens = 3;
    policy.max_tokens = 3;
    policy.max_rows = 8;
    policy.prompt_terminal_only = true;
    policy.use_slot_end = true;
    shared::MtpDrafter nano_like(terminal_passes, 2, 32, 64, policy);
    check(nano_like.default_tokens() == 3 && nano_like.max_tokens() == 3, "policy token limits");
    const DraftSequence s{0, 1};
    nano_like.reset(s, 2);
    std::array<DraftSampling, 1> cfg{};
    SampleProposals smp(cfg, 0.0);
    std::array<StepIn, 3> prows{{{0, 2, 10}, {0, 3, 11}, {0, 4, 12}}};
    std::array<ConfirmedRun, 1> prun{{{s, 1, 3, 13}}};
    std::array<DraftRequest, 1> preq{{{s, 5, 13, 3}}};
    const auto pout = nano_like.advance({RowSource::prompt, 1, prows}, prun, preq, smp);
    check(terminal_passes.original == std::vector<uint32_t>{3} && terminal_passes.kept == std::vector<uint32_t>{0},
          "prompt_terminal_only submits only the terminal row");
    check(pout.at(0).tokens.size() == 1, "use_slot_end stops chaining at mapped limit");
  }

  passes.fault = true;
  try {
    provider.advance(view, run, {}, sampler);
  } catch (const std::runtime_error &e) {
    check(std::string(e.what()) == "device fault", "execution error not propagated");
    return 0;
  }
  throw std::runtime_error("execution fault became an empty success");
}
