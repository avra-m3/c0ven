// Drive the DFlash provider without a card. Each feature and ring cell is represented by a distinct integer.
#include <array>
#include <stdexcept>

#include "api/sampling.h"
#include "models/shared/qwen-family/dflash_drafter.h"

using namespace engine;
using namespace engine::qwen_family;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F>
void invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid DFlash input accepted");
}

struct Picks : ProposalSampler {
  std::vector<std::pair<uint32_t, uint32_t>> picks;
  uint32_t reject = UINT32_MAX;
  int32_t pick(uint32_t request, uint32_t pos, const std::vector<Candidate> &c) override {
    picks.emplace_back(request, pos);
    return pos == reject ? kNoToken : c.at(0).token;
  }
};

struct List {
  uint32_t id;
  std::vector<uint32_t> &trace;
  void execute() { trace.push_back(id); }
  void synchronize() { trace.push_back(id + 4); }
};

struct Passes : DflashPasses {
  std::vector<uint32_t> trace;
  List context[2]{{0, trace}, {1, trace}}, block[2]{{2, trace}, {3, trace}};
  StepPlan step{};
  PromptPlan prompt[1 + PROMPT_MAX_RUNS]{};
  DraftPlan plan{};
  std::array<DfUpload, PROMPT_MAX_RUNS> copy{};
  uint32_t copies = 0, calls = 0;
  std::vector<DfBlock> blocks;
  std::array<int32_t, STEP_MAX_ROWS> feat{};
  std::array<int32_t, PROMPT_MAX_RUNS * STEP_MAX_RUN> pf{};
  std::array<std::array<int32_t, 32>, 3> ring{};
  std::array<uint32_t, 3> first{};
  mutable std::vector<std::pair<uint32_t, int32_t>> edges;
  enum class ConditionMode { none, flat_disagree, second_mid_disagree, second_flat_agree };
  uint32_t flat_conditioned_rows = 0;
  ConditionMode condition_mode = ConditionMode::flat_disagree;
  bool flat_unary = false;
  void df_condition(uint32_t head_row, int32_t previous, std::vector<Candidate> &row) const override {
    edges.emplace_back(head_row, previous);
    if (head_row >= flat_conditioned_rows) return;
    const int32_t token = row.front().token;
    if (head_row == 1 && condition_mode == ConditionMode::second_mid_disagree) {
      row = {{token + 1, 0.0f}, {token + 2, -0.5f}, {token, -0.5f}};
    } else if (head_row == 1 && condition_mode == ConditionMode::second_flat_agree) {
      row = {{token, 0}, {token + 1, 0}, {token + 2, 0}};
    } else {
      row = {{token + 1, 0}, {token + 2, 0}, {token, 0}};
    }
  }
  bool short_result = false;
  void df_start(uint32_t slot, uint32_t pos) override { first.at(slot) = pos; }

  DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                            std::span<const DfBlock> wanted) override {
    copies = df_context_plan(plan, view, runs, step, prompt, copy);
    calls++;
    blocks.assign(wanted.begin(), wanted.end());
    trace.clear();
    uint32_t nblockrows = 0;
    for (auto b : blocks) nblockrows += b.n;
    df_execute(2, plan.nrows, nblockrows, [&](uint32_t c) -> List & { return context[c]; },
               [&](uint32_t c) -> List & { return block[c]; });
    for (uint32_t c = 0; c < copies; c++)
      for (uint32_t i = 0; i < copy[c].n; i++) feat.at(copy[c].dst + i) = pf.at(copy[c].src + i);
    for (uint32_t r = 0; r < plan.nrows; r++)
      if (plan.rows[r].slot != DRAFT_NO_SLOT) ring.at(plan.rows[r].slot).at(plan.rows[r].pos) = feat.at(r);
    DfCandidates out;
    for (auto b : blocks) {
      int32_t value = b.token + (int32_t)b.n;
      for (uint32_t p = first.at(b.slot); p < b.pos; p++) value += ring.at(b.slot).at(p);
      out.emplace_back();
      for (uint32_t k = 1; k < b.n; k++) {
        const int32_t token = value + (int32_t)k;
        out.back().push_back({{token, flat_unary ? 0.0f : 3.0f}, {token + 1, 0}, {token + 2, 0}});
      }
    }
    if (short_result) out.at(0).pop_back();
    return out;
  }
};

}  // namespace

int main() {
  Passes lists;
  const uint32_t layers[] = {0, 4, 6, 11, 13};
  DflashDrafter provider(lists, 3, 32, 1024, layers);
  check(provider.proposes_from_history(), "block must accept the anchor after prompt context");
  const auto inputs = provider.inputs();
  check(inputs.layer_mean_bf16.data() == layers && inputs.layer_attention_input_bf16.empty() && !inputs.final_residual_f32 &&
        inputs.token_embedding && inputs.output_projection, "wrong target inputs");
  DflashDrafter mixed(lists, 3, 32, 1024, layers, DfFeature::attention_input);
  const auto mixed_inputs = mixed.inputs();
  check(mixed_inputs.layer_attention_input_bf16.data() == layers && mixed_inputs.layer_mean_bf16.empty(),
        "mixed attention inputs advertised as layer means");
  Picks pick;
  const DraftSequence a{0, 1}, b{1, 1}, z{2, 1};
  const StepIn rows[] = {{0, 0, 5}, {0, 1, 6}, {0, 2, 7}, {0, 3, 8}, {1, 0, 9}, {1, 1, 10}};
  lists.step.nrows = 6;
  for (uint32_t i = 0; i < 6; i++) lists.step.rows[i] = {rows[i].slot, rows[i].pos, (uint32_t)rows[i].token, 0};
  const ConfirmedRun runs[] = {{a, 0, 1, 20}, {b, 4, 2, 30}};
  const DraftRequest req[] = {{b, 2, 30, 2}, {z, 0, 90, 0}, {a, 1, 20, 1}};
  const TargetRows view{RowSource::decode, 0, rows};
  for (int32_t poison : {35, 715}) {
    lists.feat = {1, poison, poison, poison, 5, 6};
    for (auto seq : {a, b, z}) provider.reset(seq, 0);
    lists.calls = 0;
    pick.picks.clear();
    const auto out = provider.advance(view, runs, req, pick);
    check(lists.calls == 1 && lists.copies == 0 && lists.plan.nrows == 6 && lists.blocks.size() == 2,
          "decode did not combine context and both blocks in one existing pass");
    check(lists.trace == std::vector<uint32_t>{1, 3, 0, 2, 6, 7}, "combined lists added a submit or host wait");
    check(lists.blocks[0].slot == 1 && lists.blocks[0].n == 3 && lists.blocks[1].slot == 0 && lists.blocks[1].n == 2,
          "wrong block widths or order");
    check(out[0].tokens == std::vector<int32_t>{45, 46} && out[1].tokens.empty() &&
          out[2].tokens == std::vector<int32_t>{24}, "wrong original feature row, anchor or result order");
    for (const auto &p : out) check(p.stop == ProposalStop::budget, "wrong budget stop");
    check(lists.ring[0][1] == 0 && lists.ring[0][2] == 0 && lists.ring[0][3] == 0, "stored a rejected row");
    check(pick.picks == std::vector<std::pair<uint32_t, uint32_t>>{{0, 3}, {0, 4}, {2, 2}}, "wrong sample position");
  }
  const DraftRequest zero[] = {{a, 1, 20, 0}};
  const uint32_t calls = lists.calls;
  check(provider.advance({}, {}, zero, pick)[0].tokens.empty() && lists.calls == calls, "cap zero launched a pass");
  lists.edges.clear();
  pick.reject = 3;
  provider.advance({}, {}, req, pick);
  check(lists.edges == std::vector<std::pair<uint32_t, int32_t>>{{0, 30}, {2, 20}},
        "early stop shifted the next block's head row or anchor");
  lists.edges.clear();
  pick.reject = 4;
  const auto again = provider.advance({}, {}, req, pick);
  check(lists.trace == std::vector<uint32_t>{3, 2, 6, 7}, "proposal-only context submission");
  check(lists.edges == std::vector<std::pair<uint32_t, int32_t>>{{0, 30}, {1, 45}, {2, 20}},
        "selector did not follow the picked predecessor");
  check(!lists.plan.nrows && !lists.copies && again[0].tokens == std::vector<int32_t>{45} &&
        again[0].stop == ProposalStop::probability, "proposal-only or probability stop");

  DflashDrafter fallback(lists, 3, 32, 1024, layers, DfFeature::attention_input, /*unary_fallback=*/true);
  fallback.reset(b, 0);
  const DraftRequest retry[] = {{b, 2, 30, 3}};
  std::array<DraftSampling, 1> sampling{};
  sampling[0].settings.penalty_last_n = 8;
  sampling[0].settings.penalty_repeat = 1.2f;
  sampling[0].history = {30};
  SampleProposals sampler(sampling, 0.5);
  lists.flat_conditioned_rows = 2;
  lists.condition_mode = Passes::ConditionMode::flat_disagree;
  lists.edges.clear();
  const auto rescued = fallback.advance(view, std::span(runs).last(1), retry, sampler);
  check(rescued[0].tokens == std::vector<int32_t>{47} && rescued[0].stop == ProposalStop::probability,
        "row 0 must rescue 1/3 conditioned disagreement while row 1 rejects it below 0.375");
  check(lists.edges == std::vector<std::pair<uint32_t, int32_t>>{{0, 30}, {1, 47}},
        "next row did not use the conditioned predecessor");
  check(sampling[0].history == std::vector<int32_t>{30, 47}, "sampler history differs from kept conditioned picks");

  lists.flat_conditioned_rows = 3;
  lists.condition_mode = Passes::ConditionMode::second_mid_disagree;
  sampling[0].history = {30};
  const auto rescued_mid = fallback.advance({}, {}, retry, sampler);
  check(rescued_mid[0].tokens == std::vector<int32_t>{47, 48} && rescued_mid[0].stop == ProposalStop::probability,
        "row 1 must rescue disagreement >= 0.375 while row 2 rejects flat conditioned scores");
  check(sampling[0].history == std::vector<int32_t>{30, 47, 48}, "sampler history missed row 1 mid rescue");

  lists.flat_conditioned_rows = 3;
  lists.condition_mode = Passes::ConditionMode::second_flat_agree;
  sampling[0].history = {30};
  const auto rescued_agree = fallback.advance({}, {}, retry, sampler);
  check(rescued_agree[0].tokens == std::vector<int32_t>{47, 47} && rescued_agree[0].stop == ProposalStop::probability,
        "row 1 must rescue flat conditioned agreement while row 2 rejects flat conditioned scores");

  lists.flat_conditioned_rows = 2;
  sampling[0].history = {30};
  const auto confident = fallback.advance({}, {}, retry, sampler);
  check(confident[0].tokens.size() == 3 && confident[0].stop == ProposalStop::budget,
        "the rescue limit truncated a confident third row");

  lists.condition_mode = Passes::ConditionMode::flat_disagree;
  sampling[0].history = {30};
  const auto unguarded = provider.advance({}, {}, retry, sampler);
  check(unguarded[0].tokens.empty() && unguarded[0].stop == ProposalStop::probability,
        "disabled fallback cleared conditioned row below floor");
  check(sampling[0].history == std::vector<int32_t>{30}, "a rejected pick changed the sampler history");
  lists.flat_unary = true;
  const auto stopped = fallback.advance({}, {}, retry, sampler);
  check(stopped[0].tokens.empty() && stopped[0].stop == ProposalStop::probability, "unary floor gate bypassed the floor");
  check(sampling[0].history == std::vector<int32_t>{30}, "a rejected floor check changed the sampler history");
  lists.flat_conditioned_rows = 0;
  lists.flat_unary = false;

  lists.prompt[1] = {12, 2, 0, 0};
  lists.prompt[2] = {3, 0, 1, 12};
  lists.pf[6] = 40; lists.pf[7] = 41; lists.pf[8] = 50; lists.pf[9] = 51; lists.pf[10] = 52;
  const StepIn tail[] = {{0, 12, 50}, {0, 13, 51}, {1, 0, 10}, {1, 1, 11}, {1, 2, 12}};
  const ConfirmedRun tails[] = {{a, 10, 2, kNoToken}, {b, 12, 3, 20}};
  provider.reset(a, 12);
  provider.reset(b, 0);
  const TargetRows prompt{RowSource::prompt, 10, tail};
  check(provider.advance(prompt, tails, {}, pick).empty() && lists.blocks.empty(), "context-only ran the head");
  check(lists.trace == std::vector<uint32_t>{1, 0, 4, 5}, "context-only block submission");
  check(lists.plan.nrows == 5 && lists.copies == 2 && lists.copy[0].src == 6 && lists.copy[1].src == 8 &&
        lists.copy[1].dst == 2, "wrong prompt-tail uploads");
  const DraftRequest after[] = {{a, 14, 40, 1}, {b, 3, 20, 1}};
  pick.reject = UINT32_MAX;
  const auto sampled = provider.advance({}, {}, after, pick);
  check(sampled[0].tokens == std::vector<int32_t>{124} && sampled[1].tokens == std::vector<int32_t>{176},
        "did not draft from the ingested prompt tail");
  provider.reset(a, 12);
  provider.reset(b, 0);
  const uint32_t prev = lists.calls;
  const auto both = provider.advance(prompt, tails, after, pick);
  check(both[0].tokens == sampled[0].tokens && both[1].tokens == sampled[1].tokens && lists.calls == prev + 1,
        "combined prompt/block disagrees with separate passes");
  provider.reset(a, 2);
  const StepIn early[] = {{0, 2, 1}};
  const ConfirmedRun miss[] = {{a, 0, 1, kNoToken}};
  invalid([&] { provider.advance({RowSource::prompt, 0, early}, miss, {}, pick); });
  provider.reset(a, 0);
  lists.step.rows[0].token++;
  invalid([&] { provider.advance(view, std::span(runs, 1), {}, pick); });

  provider.reset(a, 29);
  const DraftRequest edge[] = {{a, 29, 10, 3}};
  const auto last = provider.advance({}, {}, edge, pick);
  check(lists.blocks[0].n == 4 && last[0].tokens == std::vector<int32_t>{15} &&
        last[0].stop == ProposalStop::unavailable, "shortened the noncausal block near the context limit");
  lists.short_result = true;
  try {
    provider.advance({}, {}, edge, pick);
  } catch (const std::runtime_error &) {
    return 0;
  }
  throw std::runtime_error("short DFlash result accepted");
}
