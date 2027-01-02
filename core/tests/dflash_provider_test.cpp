// Drive the DFlash provider without a card. Each feature and ring cell is represented by a distinct integer.
#include <array>
#include <stdexcept>

#include "models/shared/dflash_drafter.h"

using namespace engine;
using namespace engine::shared;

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
  PromptPlan packed[1 + PROMPT_MAX_RUNS]{};
  uint32_t calls = 0;
  std::vector<DfBlock> blocks;
  std::array<int32_t, STEP_MAX_ROWS> feat{};
  std::array<std::array<int32_t, 32>, 3> ring{};
  std::array<uint32_t, 3> first{};
  bool short_result = false;
  void df_start(uint32_t slot, uint32_t pos) override { first.at(slot) = pos; }

  DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                            std::span<const DfBlock> wanted) override {
    df_context_plan(plan, view, runs, step, prompt, packed);
    calls++;
    blocks.assign(wanted.begin(), wanted.end());
    trace.clear();
    uint32_t nblockrows = 0;
    for (auto b : blocks) nblockrows += b.n;
    df_execute(2, plan.nrows, nblockrows, [&](uint32_t c) -> List & { return context[c]; },
               [&](uint32_t c) -> List & { return block[c]; });
    for (uint32_t r = 0; r < plan.nrows; r++)
      if (plan.rows[r].slot != DRAFT_NO_SLOT) ring.at(plan.rows[r].slot).at(plan.rows[r].pos) = feat.at(r);
    DfCandidates out;
    for (auto b : blocks) {
      int32_t value = b.token + (int32_t)b.n;
      for (uint32_t p = first.at(b.slot); p < b.pos; p++) value += ring.at(b.slot).at(p);
      out.emplace_back();
      for (uint32_t k = 1; k < b.n; k++) out.back().push_back({{value + (int32_t)k, 0}});
    }
    if (short_result) out.at(0).pop_back();
    return out;
  }
};

}  // namespace

int main() {
  {
    struct Scores : DflashPasses {
      void df_start(uint32_t, uint32_t) override {}
      DfCandidates df_pass_rows(TargetRows, std::span<const ConfirmedRun>, std::span<const DfBlock> blocks) override {
        DfCandidates out;
        for (auto block : blocks)
          out.emplace_back(block.n - 1, std::vector<Candidate>{{0, 2}, {1, 1}, {2, 0}});
        return out;
      }
    } scores;
    struct Sample : ProposalSampler {
      int32_t pick(uint32_t request, uint32_t pos, const std::vector<Candidate> &c) override {
        check(c.size() == 2, "selector must cut before scoring");
        if (!request) return kNoToken;
        if (pos == 1) {
          check(c[0].token == 1 && c[0].logit == 5, "selector lost the anchor or packed row");
          return c[1].token;
        }
        check(c[0].token == 0 && c[1].logit == -1, "selector used argmax instead of the sampled token");
        return c[0].token;
      }
    } sample;
    float projected[] = {1, 0, 2, 1};
    // BF16: predecessor [-1, 1, 1], successor [0, 2, 8]. Token 2 must stay below the unary cut.
    scores.selector = {1, 2, {0xbf80, 0x3f80, 0x3f80}, {0, 0x4000, 0x4100}, projected};
    DflashDrafter draft(scores, 2, 32, 3, {});
    const DraftRequest wanted[] = {{{0, 1}, 0, 0, 2}, {{1, 1}, 0, 2, 2}};
    for (auto &r : wanted) draft.reset(r.sequence, 0);
    auto result = draft.advance({}, {}, wanted, sample);
    check(result[0].tokens.empty() && result[1].tokens == std::vector<int32_t>({0, 0}), "selector sampling");
  }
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
  check(provider.default_min_p() == 0.5, "unexpected default DFlash probability floor");
  check(!provider.adaptive_stop(), "must opt in to a full vocabulary");
  lists.full_vocabulary = true;
  check(provider.adaptive_stop(), "full head cannot use a default stop");
  DflashDrafter mapped(lists, 3, 32, 1024, layers, DfFeature::attention_input, 0.55);
  check(mapped.default_min_p() == 0.55 && !mapped.adaptive_stop(), "configured DFlash floor not preserved");
  lists.full_vocabulary = false;
  Picks pick;
  const DraftSequence a{0, 1}, b{1, 1}, z{2, 1};
  {
    DflashDrafter wide(lists, 3, 8192, 1024, layers, DfFeature::attention_input, 0.5, 2048);
    check(!wide.prompt_suffix(1024, 2048) && wide.prompt_suffix(1024, 1536) == 512 &&
              wide.prompt_suffix(1024, 512) == 1024 && wide.prompt_suffix(512, 0) == 512,
          "window split across chunks");
    check(wide.prompt_suffix(4096, 0) == 2048 && wide.prompt_suffix(7, 0) == 7, "window or restore bound");
    check(!provider.prompt_suffix(32, 1) && provider.prompt_suffix(32, 0) == STEP_MAX_RUN, "final tail only");
    const PromptPlan source[1 + PROMPT_MAX_RUNS] = {{21}, {20, 40, 0, 0}, {1, 99, 1, 20}};
    const PromptPlan packed[1 + PROMPT_MAX_RUNS] = {{18}, {17, 43, 0, 0}, {1, 99, 1, 17}};
    std::array<StepIn, 21> meta{};
    meta[3].pos = 43;
    meta[20].pos = 99;
    const TargetRows prompt_view{RowSource::prompt, 0, meta};
    ConfirmedRun suffix[] = {{a, 3, 17, 7}, {b, 20, 1, 9}};
    check_df_suffixes(prompt_view, suffix, source, packed);
    for (auto bad : {ConfirmedRun{a, 2, 18, 7}, ConfirmedRun{a, 3, 18, 7}, ConfirmedRun{z, 3, 17, 7}}) {
      suffix[0] = bad;
      invalid([&] { check_df_suffixes(prompt_view, suffix, source, packed); });
    }
  }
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
    check(lists.calls == 1 && lists.plan.nrows == 6 && lists.blocks.size() == 2,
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
  pick.reject = 4;
  const auto again = provider.advance({}, {}, req, pick);
  check(lists.trace == std::vector<uint32_t>{3, 2, 6, 7}, "proposal-only context submission");
  check(!lists.plan.nrows && again[0].tokens == std::vector<int32_t>{45} &&
        again[0].stop == ProposalStop::probability, "proposal-only or probability stop");

  lists.prompt[1] = {12, 2, 0, 0};
  lists.prompt[2] = {3, 0, 1, 12};
  df_pack_prompt(lists.packed, 0, lists.prompt[1], 2, 8);
  df_pack_prompt(lists.packed, 1, lists.prompt[2], 3, 8);
  check(lists.packed->n == 5 && lists.packed[1].pos0 == 12 && lists.packed[2].row0 == 2, "packed suffixes");
  invalid([&] { df_pack_prompt(lists.packed, 1, lists.prompt[2], 4, 8); });
  lists.ring[0][12] = 40; lists.ring[0][13] = 41;
  lists.ring[1][0] = 50; lists.ring[1][1] = 51; lists.ring[1][2] = 52;
  const StepIn tail[] = {{0, 12, 50}, {0, 13, 51}, {1, 0, 10}, {1, 1, 11}, {1, 2, 12}};
  const ConfirmedRun tails[] = {{a, 10, 2, kNoToken}, {b, 12, 3, 20}};
  provider.reset(a, 12);
  provider.reset(b, 0);
  const TargetRows prompt{RowSource::prompt, 10, tail};
  check(provider.advance(prompt, tails, {}, pick).empty() && lists.blocks.empty(), "context-only ran the head");
  check(lists.trace.empty() && !lists.plan.nrows, "prompt suffixes projected twice");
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
