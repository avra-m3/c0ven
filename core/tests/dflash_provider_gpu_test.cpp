// Compare bound and direct DFlash list calls on the same target features, block sizes and sampler settings.
#include <algorithm>
#include <array>
#include <iterator>
#include <map>

#include "api/sampling.h"
#ifdef TEST_QWEN4
#include "models/qwen4/model.h"
namespace tested = engine::qwen4;
#else
#include "models/qwen4exp/model.h"
namespace tested = engine::qwen4exp;
#endif
#include "test_util.h"

using namespace engine;
using shared::DfBlock;

namespace {

// TraceRow order depends on elapsed time. Compare every card's kernel names and launch counts. On grouped layouts,
// only the last group's cards run the drafter; the other cards have no DFlash list and an empty trace.
std::vector<std::map<std::string, uint32_t>> trace(const tested::Model &model) {
  std::vector<std::map<std::string, uint32_t>> out(model.info().cards);
  for (uint32_t c = 0; c < out.size(); c++) {
    for (const auto &row : model.df_trace(c)) out[c][row.kernel] = row.launches;
    EXPECT(model.df_on_card(c) == !out[c].empty(), "DFlash trace on a card without the drafter, or none on one with it");
  }
  return out;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  Options opt;
#ifdef TEST_QWEN4
  const char *path = std::getenv("QWEN4_35B_GGUF"), *dir = std::getenv("QWEN4_DFLASH_DIR");
  if (!path || !dir) return test::skip("set QWEN4_35B_GGUF and QWEN4_DFLASH_DIR");
  opt.draft_dir = dir;
#else
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  const char *dir = std::getenv("FLASH_DFLASH_DIR");
  opt.draft_dir = dir ? dir : "/models/dflash";
#endif
  if (!shared::is_dflash_dir(opt.draft_dir)) return test::skip("no DFlash weights in " + opt.draft_dir);
  opt.max_ctx = 256;
  opt.slots = 2;
  opt.prompt_chunk = 64;
  opt.trace = true;
  opt.hugetlb_arena = true;
  opt.rare_on_cpu = false;
  tested::Model model(path, opt);
  auto *provider = model.drafter();
  EXPECT(provider, "no bound DFlash provider");
  const auto inputs = provider->inputs();
  const auto config = tested::read_df_config(opt.draft_dir);
  EXPECT(!inputs.final_residual_f32 && inputs.token_embedding && inputs.output_projection, "wrong target products");
#ifdef TEST_QWEN4
  EXPECT(provider->prompt_window() == config.shape.sliding_window, "wrong DFlash prompt window");
  EXPECT(inputs.layer_mean_bf16.empty() && std::ranges::equal(inputs.layer_attention_input_bf16, config.targets),
         "wrong mixed attention inputs or layer order");
#else
  EXPECT(inputs.layer_attention_input_bf16.empty() && std::ranges::equal(inputs.layer_mean_bf16, config.targets),
         "wrong layer means or layer order");
#endif

  const DraftSequence a{0, 1}, b{1, 1};
  const StepIn rows[] = {{0, 0, 10}, {0, 1, 11}, {0, 2, 12}, {0, 3, 13}, {1, 0, 20}, {1, 1, 21}};
  const auto prepare = [&] {
    model.reset_slot(0);
    model.reset_slot(1);
    model.step(rows, 6, true);
    const CommitRun committed[] = {{1, 0, 0, 0}, {2, 0, 1, 4}};
    model.commit_runs(committed, 2);
  };
  const DfBlock blocks[] = {{1, 2, 60, 4}, {0, 1, 30, 3}};
  const DraftRequest requests[] = {{b, 2, 60, 3}, {a, 1, 30, 2}};
  const ConfirmedRun confirmed[] = {{a, 0, 1, 30}, {b, 4, 2, 60}};
  engine_settings settings{};
  settings.seed = 129;
  settings.temperature = 0.8f;
  settings.penalty_repeat = 1.2f;
  settings.penalty_last_n = 8;
  const std::array<DraftSampling, 2> states{{{settings, {20, 21, 60}}, {settings, {10, 30}}}};
  prepare();
  model.df_start(0, 0);
  model.df_start(1, 0);
  auto legacy = model.df_pass(rows, 6, blocks, 2);
  // Rerank before another pass replaces the selector's projected features.
  std::array<std::vector<int32_t>, std::size(requests)> want;
  uint32_t row = 0;
  for (size_t i = 0; i < want.size(); i++) {
    auto history = states[i].history;
    for (uint32_t k = 0; k < requests[i].max_tokens; k++) {
      auto &scores = legacy.at(i).at(k);
      model.df_selector().rerank(row++, history.back(), scores);
      const int32_t token = sample_p(scores, settings, requests[i].anchor_pos + 1 + k, history).first;
      want[i].push_back(token);
      history.push_back(token);
    }
  }
  const auto launches = trace(model);
  for (bool together : {false, true}) {
    prepare();
    provider->reset(a, 0);
    provider->reset(b, 0);
    auto histories = states;
    SampleProposals sampler(histories, 0);
    const TargetRows view{RowSource::decode, 0, rows};
    if (!together) provider->advance(view, confirmed, {}, sampler);
    const auto got = together ? provider->advance(view, confirmed, requests, sampler)
                              : provider->advance({}, {}, requests, sampler);
    EXPECT(got.size() == want.size(), "wrong number of DFlash proposals");
    for (size_t i = 0; i < got.size(); i++) {
      EXPECT(got[i].stop == ProposalStop::budget, "unexpected DFlash stop");
      EXPECT(got[i].tokens == want[i], "different proposals for block %zu", i);
    }
    EXPECT(launches == trace(model), "changed the DFlash block list");
  }

  // Compare a full context with the same block restricted to the final two rows.
  const int32_t tokens[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  engine::Model::PromptRun prompts[] = {{0, 0, tokens, 12, kNoToken, kNoToken}, {1, 0, tokens, 2, kNoToken, kNoToken}};
  for (auto &run : prompts) run.draft_rows = provider->prompt_suffix(run.n, 0);
  model.reset_slot(0);
  model.reset_slot(1);
  model.prompt_runs(prompts, 2);
  const StepIn tail[] = {{0, 10, 20}, {0, 11, 21}, {1, 0, 10}, {1, 1, 11}};
  model.df_start(0, 10);
  model.df_start(1, 0);
  const DfBlock prompt_block[] = {{0, 12, 60, 4}};
  const DraftRequest ask[] = {{a, 12, 60, 3}};
  const auto prev = model.df_pass(nullptr, 0, prompt_block, 1);
  std::vector<int32_t> prompt_want;
  for (uint32_t k = 0; k < ask[0].max_tokens; k++) {
    auto scores = prev.at(0).at(k);
    model.df_selector().rerank(k, k ? prompt_want.back() : ask[0].anchor, scores);
    prompt_want.push_back(scores.at(0).token);
  }
  provider->reset(a, 10);
  provider->reset(b, 0);
  const ConfirmedRun tails[] = {{a, 10, 2, 60}, {b, 12, 2, kNoToken}};
  std::array<DraftSampling, 1> state{};
  SampleProposals greedy(state, 0);
  const auto got = provider->advance({RowSource::prompt, 10, tail}, tails, ask, greedy);
  EXPECT(got.size() == 1 && got[0].stop == ProposalStop::budget, "prompt block did not reach its budget");
  EXPECT(got[0].tokens == prompt_want, "different proposals from the prompt tail");
  std::array<StepIn, 12> full{};
  for (uint32_t i = 0; i < full.size(); ++i) full[i] = {0, i, tokens[i]};
  const uint32_t first = prompts[0].n - prompts[0].draft_rows;
  provider->reset(a, first);
  const ConfirmedRun all[] = {{a, first, prompts[0].draft_rows, 60}};
  provider->advance({RowSource::prompt, 0, full}, all, {}, greedy);
  const auto wide = model.df_pass(nullptr, 0, prompt_block, 1);
  EXPECT(wide[0][0].at(0).logit != prev[0][0].at(0).logit, "older prompt rows had no effect");
  return 0;
}
