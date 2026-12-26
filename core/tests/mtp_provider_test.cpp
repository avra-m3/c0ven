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
    policy.chain_reserve = 0;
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

  // Global max_ctx_ bound enforced before first pick and clamps default mtp_end() (UINT32_MAX).
  {
    struct RecordingSampler : ProposalSampler {
      std::vector<std::pair<uint32_t, uint32_t>> seen;
      int32_t pick(uint32_t req, uint32_t pos, const std::vector<Candidate> &c) override {
        seen.emplace_back(req, pos);
        return c.at(0).token;
      }
    };
    struct EndPasses : Passes {
      std::array<uint32_t, 2> ends{UINT32_MAX, UINT32_MAX};
      uint32_t mtp_end(uint32_t slot) override { return ends.at(slot); }
    };

    // No room: anchor at max_ctx-1 (7 for max_ctx=8) must never call pick(pos=8).
    EndPasses ep;
    ep.residual = {1, 2, 3, 4, 5, 6};
    shared::MtpPolicy pol{};
    pol.default_tokens = 3;
    pol.max_tokens = 3;
    pol.use_slot_end = true;
    pol.chain_reserve = 0;
    shared::MtpDrafter bound_drafter(ep, 2, 8, 64, pol);
    const DraftSequence s0{0, 1}, s1{1, 1};
    bound_drafter.reset(s0, 6);
    std::array<StepIn, 1> row0{{{0, 6, 10}}};
    std::array<ConfirmedRun, 1> run0{{{s0, 0, 1, 11}}};
    std::array<DraftRequest, 1> req0{{{s0, 7, 11, 3}}};
    RecordingSampler smp;
    const auto none_out = bound_drafter.advance({RowSource::decode, 0, row0}, run0, req0, smp);
    check(none_out[0].tokens.empty() && smp.seen.empty(), "anchor at max_ctx-1 produces no pick");

    // One room: anchor at 6 -> pick at 7 only, never chains to 8 even with default UINT32_MAX mtp_end.
    const DraftSequence s0_next{0, 2};
    bound_drafter.release(s0);
    bound_drafter.reset(s0_next, 5);
    std::array<StepIn, 1> row1{{{0, 5, 10}}};
    std::array<ConfirmedRun, 1> run1{{{s0_next, 0, 1, 11}}};
    std::array<DraftRequest, 1> req1{{{s0_next, 6, 11, 3}}};
    const auto one_out = bound_drafter.advance({RowSource::decode, 0, row1}, run1, req1, smp);
    check(one_out[0].tokens.size() == 1 && smp.seen.size() == 1 && smp.seen[0].second == 7,
          "default mtp_end clamped by max_ctx");

    // Two slots with different slot_end values and reordered requests.
    EndPasses ep2;
    ep2.residual = {1, 2, 3, 4, 5, 6};
    ep2.ends = {6, 8};  // slot 0 stops after pos 5 (anchor 4); slot 1 stops after pos 7 (anchor 4 -> 5, 6, 7)
    shared::MtpDrafter two_slot(ep2, 2, 8, 64, pol);
    two_slot.reset(s0, 3);
    two_slot.reset(s1, 3);
    std::array<StepIn, 2> rows2{{{0, 3, 10}, {1, 3, 12}}};
    std::array<ConfirmedRun, 2> runs2{{{s0, 0, 1, 11}, {s1, 1, 1, 13}}};
    std::array<DraftRequest, 2> reqs2{{{s1, 4, 13, 3}, {s0, 4, 11, 3}}};
    RecordingSampler smp2;
    const auto out2 = two_slot.advance({RowSource::decode, 0, rows2}, runs2, reqs2, smp2);
    check(out2[0].tokens.size() == 3 && out2[1].tokens.size() == 1, "per-slot ends with reordered requests");
    check(ep2.original == std::vector<uint32_t>{0, 1} && ep2.kept == std::vector<uint32_t>{1, 0},
          "reordered request kept indices match original residual source rows");

    // prompt_terminal_only allows run.n > max_run while bounding total catch-up rows by max_rows.
    EndPasses ep3;
    ep3.residual = {1, 2, 3, 4, 5, 6};
    shared::MtpPolicy term_pol{};
    term_pol.default_tokens = 2;
    term_pol.max_tokens = 2;
    term_pol.max_run = 1;
    term_pol.max_rows = 2;
    term_pol.prompt_terminal_only = true;
    shared::MtpDrafter term_d(ep3, 2, 16, 64, term_pol);
    term_d.reset(s0, 0);
    std::array<StepIn, 3> prows3{{{0, 0, 1}, {0, 1, 2}, {0, 2, 3}}};
    std::array<ConfirmedRun, 1> prun3{{{s0, 0, 3, 4}}};
    std::array<DraftRequest, 1> preq3{{{s0, 3, 4, 2}}};
    RecordingSampler smp3;
    const auto out3 = term_d.advance({RowSource::prompt, 0, prows3}, prun3, preq3, smp3);
    check(out3[0].tokens.size() == 2 && ep3.original == std::vector<uint32_t>{2},
          "prompt_terminal_only ignores run.n > max_run");

    // Invalid policy combinations refused at construction.
    shared::MtpPolicy bad_default{};
    bad_default.default_tokens = 4;
    bad_default.max_tokens = 3;
    refused([&] { shared::MtpDrafter d(ep, 2, 8, 64, bad_default); });
    shared::MtpPolicy bad_max{};
    bad_max.max_tokens = STEP_MAX_RUN;
    refused([&] { shared::MtpDrafter d(ep, 2, 8, 64, bad_max); });
    shared::MtpPolicy bad_rows{};
    bad_rows.max_rows = 0;
    refused([&] { shared::MtpDrafter d(ep, 2, 8, 64, bad_rows); });
    shared::MtpPolicy bad_run{};
    bad_run.max_run = STEP_MAX_RUN + 1;
    refused([&] { shared::MtpDrafter d(ep, 2, 8, 64, bad_run); });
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
