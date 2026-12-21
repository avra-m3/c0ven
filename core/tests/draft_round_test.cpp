// Level 1 (docs/TESTING.md): the native engine verifies scripted proposals against target logits on the host.
#include <algorithm>

#include "api/open_engine.h"
#include "cpu/features.h"
#include "models/shared/qwen-family/dflash_drafter.h"
#include "models/shared/qwen-family/mtp_drafter.h"
#include "draft_plan.h"
#include "fake_model.h"

namespace {

using namespace engine;
using Logits = std::vector<Candidate>;
using Row = test::DraftToken;
using test::run_plan;
using Run = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // slot, position, original row, count

enum class Graph { mtp, dflash, dflash_attention };
Graph graph;
bool offer_sibling = false, spare_row = false;

struct RoundModel : test::FakeModel, qwen_family::MtpPasses, qwen_family::DflashPasses {
  explicit RoundModel(const Options &opt) : FakeModel(opt) {
    if (graph == Graph::mtp)
      provider = std::make_unique<qwen_family::MtpDrafter>(*this, opt.slots, opt.max_ctx, info().vocab);
    else {
      using qwen_family::DfFeature;
      const auto feature = graph == Graph::dflash ? DfFeature::layer_mean : DfFeature::attention_input;
      provider = std::make_unique<qwen_family::DflashDrafter>(*this, opt.slots, opt.max_ctx, info().vocab,
                                                             std::span<const uint32_t>{}, feature);
    }
  }
  std::unique_ptr<Drafter> provider;
  bool promoted = false;
  bool terminal_forks() const override { return graph != Graph::mtp; }
  void promote_terminal() override { promoted = true; }
  bool fixed_drafts = false, lookup_prompt = false;
  Drafter *drafter() override { return provider.get(); }
  std::vector<std::vector<int32_t>> guesses;
  std::vector<Logits> target;
  std::vector<Row> inputs, successors;
  std::vector<Run> commits;
  std::vector<uint32_t> sources;

  bool step_fits(const StepIn *, uint32_t n) const override { return n <= STEP_MAX_RUN; }

  std::vector<Logits> step(const StepIn *rows, uint32_t n, bool window, StepInput) override {
    inputs.clear();
    for (uint32_t i = 0; i < n; i++) inputs.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    if (window) {
      EXPECT(n == target.size(), "window has %u rows, expected %zu", n, target.size());
      return target;
    }
    if (lookup_prompt) return {{{12, 1}}};
    EXPECT(n == 1 && rows[0].pos < 2, "expected a priming step");
    return {{{(int32_t)(6 * rows[0].slot + rows[0].pos + 1), 1}}};
  }
  void commit(uint32_t slot, uint32_t pos, uint32_t n) override { commits = {{slot, pos, 0, n}}; }
  void commit_runs(const CommitRun *runs, uint32_t n) override {
    commits.clear();
    for (uint32_t i = 0; i < n; i++) commits.emplace_back(runs[i].slot, runs[i].pos0, runs[i].row0, runs[i].n);
  }

  // A draft from a measured window reads its original source row. A wrong row changes the next verification.
  Logits first(uint32_t slot, uint32_t pos, uint32_t from) const {
    if (fixed_drafts) return {{11, 1}};
    if (target.empty()) return pos == 1 ? Logits{{guesses.at(slot).at(0), 1}} : Logits{};
    return {target.at(from).front()};
  }

  Logits later(uint32_t slot, uint32_t pos) const {
    if (fixed_drafts) return {{11, 1}};
    const auto &g = guesses.at(slot);
    if (target.empty() && pos >= 2 && pos - 1 < g.size()) return {{g[pos - 1], 1}};
    return {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}};  // below draft_min_p
  }

  void mtp_start(uint32_t, uint32_t) override {}
  std::vector<Logits> mtp_target_rows(RowSource, const StepIn *rows, uint32_t n,
                                      const std::vector<uint32_t> &keep, const uint32_t *from) override {
    sources.assign(from, from + n);
    successors.clear();
    for (uint32_t i = 0; i < n; i++) successors.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    std::vector<Logits> out;
    for (uint32_t i : keep) out.push_back(first(rows[i].slot, rows[i].pos, from[i]));
    return out;
  }
  std::vector<Logits> mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *) override {
    std::vector<Logits> out;
    for (uint32_t i = 0; i < n; i++) out.push_back(later(rows[i].slot, rows[i].pos));
    return out;
  }

  void df_start(uint32_t, uint32_t) override {}
  qwen_family::DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                       std::span<const qwen_family::DfBlock> blocks) override {
    sources.clear();
    successors.clear();
    for (const auto &run : runs)
      for (uint32_t k = 0; k < run.n; k++) {
        const uint32_t i = run.row0 + k;
        const StepIn &r = view.rows[i];
        sources.push_back(i);
        successors.emplace_back(r.slot, r.pos, k + 1 < run.n ? view.rows[i + 1].token : run.successor);
      }
    qwen_family::DfCandidates out;
    for (const auto &b : blocks) {
      const auto it = std::find_if(runs.begin(), runs.end(), [&](const auto &r) { return r.sequence.slot == b.slot; });
      EXPECT(it != runs.end(), "decode context and block must share a pass");
      std::vector<Logits> block{first(b.slot, b.pos - 1, it->row0 + it->n - 1)};
      for (uint32_t k = 1; k + 1 < b.n; k++) block.push_back(later(b.slot, b.pos - 1 + k));
      if (offer_sibling && b.pos == 2 && block.size() == 3) {
        block[1] = {{5, 0.1f}, {7, 0}};
        block[2] = spare_row ? Logits{{6, 0.2f}, {8, 0}, {9, 0}} : Logits{{6, 0.2f}, {8, 0}};
      }
      out.push_back(std::move(block));
    }
    return out;
  }
};

RoundModel *model;
std::unique_ptr<Model> open_round_model(const std::string &, const Options &opt) {
  auto m = std::make_unique<RoundModel>(opt);
  model = m.get();
  return m;
}

struct Writer {
  std::vector<int32_t> guesses;
  engine_settings settings{};
};

engine_ctx *open(uint32_t slots, uint32_t draft_max = 3) {
  engine_config c{};
  c.model_path = "fake";
  c.slots = slots;
  c.draft_max = draft_max;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_round_model) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  return e;
}

engine_stats stats(engine_ctx *e) {
  engine_stats value;
  EXPECT(engine_read_stats(e, &value) == ENGINE_OK, "stats");
  return value;
}

engine_ctx *prime(std::initializer_list<Writer> writers, uint32_t limit = 3) {
  engine_ctx *e = open((uint32_t)writers.size(), limit);
  uint32_t s = 0;
  const int32_t prompt = 6;
  // Prime each writer alone so its guesses do not depend on measured round times.
  for (auto w : writers) {
    model->guesses.push_back(std::move(w.guesses));
    w.settings.max_tokens = 32;
    EXPECT(engine_admit(e, s, &w.settings, &prompt, 1) == ENGINE_OK, "admit %u", s);
    run_plan(e, {s}, 2);
    run_plan(e, {s});
    s++;
  }
  return e;
}

engine_settings seeded() {
  engine_settings s{};
  s.seed = 68;
  s.temperature = 1;
  s.penalty_repeat = 1;
  s.penalty_present = 8;
  s.penalty_last_n = 4;
  return s;
}

// Every block proposes the full length and the target rejects its first draft. The first shorter probe
// depends only on this history, so the test needs no assumptions about the host's clock.
void single_depth(uint32_t limit, uint32_t length = 56) {
  engine_ctx *e = open(1, limit);
  model->fixed_drafts = true;
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = length;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, 4);  // room for a full window even at the last anchor
  const uint32_t full = limit ? limit : 7;
  const bool probe = !limit && length == 56;
  for (uint32_t i = 0; i < 7; i++) {
    const uint32_t depth = probe && i >= 5 ? 1 : full;
    model->target.assign(1 + depth, {{12, 1}});
    const auto tokens = run_plan(e, {0});
    EXPECT((tokens == std::vector<Row>{{0, i + 2, 12}}), "wrong token at round %u", i);
  }
  const auto st = stats(e);
  EXPECT(st.layer_stop_choice == (probe ? 2u : 0u) && st.layer_stop_max == (probe ? 5u : 7u),
         "wrong reasons for stopping at limit %u", limit);
  engine_close(e);
}

// One writer has a short proposal in hand when the other joins. The pair shares the next
// block, then its survivor must learn from its own lone passes, not either writer's shared ones.
void join_and_leave(uint32_t limit) {
  engine_ctx *e = open(2, limit);
  model->fixed_drafts = true;
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = 56;
  for (uint32_t s : {0u, 1u}) {
    EXPECT(engine_admit(e, s, &settings, &prompt, 1) == ENGINE_OK, "admit %u", s);
    run_plan(e, {s}, 16);
    model->target.assign(8, {{12, 1}});
    for (uint32_t i = 0; i < (s ? 1u : 5u); i++) run_plan(e, {s});
  }

  // The model fits eight rows: one and five guesses, or three each with the explicit limit.
  EXPECT((run_plan(e, {0, 1}) == std::vector<Row>{{0, 7, 12}, {1, 3, 12}}), "join changed the tokens");
  const auto second = std::find_if(model->inputs.begin(), model->inputs.end(),
                                   [](Row r) { return std::get<0>(r) == 1; });
  EXPECT(second - model->inputs.begin() == (limit ? 4 : 2), "wrong split on joining");
  model->target.assign(6, {{12, 1}});
  EXPECT((run_plan(e, {0, 1}) == std::vector<Row>{{0, 8, 12}, {1, 4, 12}}), "pair changed the tokens");
  EXPECT(std::get<0>(model->inputs[2]) == 0 && std::get<0>(model->inputs[3]) == 1, "expected two drafts each");

  EXPECT(engine_release(e, 0) == ENGINE_OK, "release first writer");
  model->target.assign(3, {{12, 1}});
  run_plan(e, {1});  // still holds the shared proposal
  for (uint32_t i = 0; i < 5; i++) {
    model->target.assign(!limit && i == 4 ? 2 : 8, {{12, 1}});
    EXPECT((run_plan(e, {1}) == std::vector<Row>{{1, 6 + i, 12}}), "wrong survivor token %u", i);
  }
  engine_close(e);
}

void unequal_windows(int32_t poison) {
  engine_ctx *e = prime({{{3, 4, 5}}, {{9}, seeded()}});
  // Slot 0 is greedy. Slot 1 penalises its anchor 8, draws 9 and then penalises the newly accepted 9.
  model->target = {{{12, 1.2f}, {3, 1}}, {{poison, 1}}, {{poison, 1}}, {{poison, 1}},
                   {{8, 2}, {10, 1}, {9, 1}}, {{9, 3}, {11, 1}}};
  auto tokens = run_plan(e, {0, 1});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 3}, {0, 4, 4}, {0, 5, 5}, {1, 2, 8}, {1, 3, 9}}),
         "anchor and guesses differ");
  EXPECT((tokens == std::vector<Row>{{0, 3, 12}, {1, 3, 9}, {1, 4, 11}}), "wrong replacement or bonus token");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 1}, {1, 2, 4, 2}}), "wrong commit ranges");
  EXPECT((model->sources == std::vector<uint32_t>{0, 4, 5}), "catch-up did not read original rows");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 12}, {1, 2, 9}, {1, 3, 11}}), "wrong confirmed successors");

  const auto st = stats(e);
  EXPECT(st.layer_drafts_1 == 2 && st.layer_drafts_2 == 1 && st.layer_drafts_3 == 1 &&
         st.layer_accepted_1 == 1 && st.layer_accepted_2 == 0 && st.layer_stop_max == 1 && st.layer_stop_p == 1,
         "mixed round counters");

  model->target = {{{12, 1}}, {{10, 1}}, {{9, 1}}, {{14, 1}}};
  tokens = run_plan(e, {0, 1});
  EXPECT((model->inputs == std::vector<Row>{{0, 3, 12}, {0, 4, 12}, {1, 4, 11}, {1, 5, 9}}),
         "next anchors or proposals depend on rejected rows");
  EXPECT((tokens == std::vector<Row>{{0, 4, 12}, {0, 5, 10}, {1, 5, 9}, {1, 6, 14}}), "wrong next tokens");
  engine_close(e);
}

#ifdef ENGINE_TERMINAL_FORK
void terminal_window(bool side, bool spare = false) {
  spare_row = spare;
  offer_sibling = true;
  engine_ctx *e = prime({{{4, 5, 6}, {}}});
  offer_sibling = false;
  const int32_t pick = side ? 7 : 5, next = side ? 14 : 13;
  model->target = {{{4, 1}}, {{pick, 1}}, {{13, 1}}, {{14, 1}}};
  auto tokens = run_plan(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 4}, {0, 4, 5}, {0, 5, 7}}), "fork inputs");
  EXPECT(model->promoted == side, "wrong branch");
  EXPECT((tokens == std::vector<Row>{{0, 3, 4}, {0, 4, pick}, {0, 5, next}}), "wrong branch samples");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 4}, {0, 3, pick}, {0, 4, next}}), "wrong context");
  const auto st = stats(e);
  EXPECT(st.layer_drafts_2 == 2 && st.layer_drafts_3 == 0 && st.layer_accepted_2 == 1, "fork counters");
  EXPECT(st.layer_stop_p == unsigned(spare), "wrong probability stop");
  engine_close(e);
}
#endif

void partial_window() {
  engine_ctx *e = prime({{{4, 5, 6}, seeded()}});
  // At position 3 the anchor 2 is penalised. The draw picks 4; greedy would take 3.
  // At position 4 the newly accepted 4 is in the penalty window, so 7 replaces the second guess.
  model->target = {{{2, 2}, {3, 1}, {4, 1}}, {{4, 3}, {7, 1}}, {{13, 1}}, {{14, 1}}};
  auto tokens = run_plan(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 4}, {0, 4, 5}, {0, 5, 6}}), "wrong proposals");
  EXPECT((tokens == std::vector<Row>{{0, 3, 4}, {0, 4, 7}}), "wrong penalised target samples");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 2}}), "partial commit");
  EXPECT((model->sources == std::vector<uint32_t>{0, 1}), "partial catch-up");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 4}, {0, 3, 7}}), "wrong partial successors");
  engine_close(e);
}

void unequal_budgets(uint32_t limit = 3) {
  engine_ctx *e = prime({{{3}}, {{9}}, {{15}}}, limit);
  model->fixed_drafts = true;
  model->target.assign(6, {{0, 1}});
  run_plan(e, {0, 1, 2});  // All three reject. Eight rows leave five proposals for the next round.
  model->target.assign(8, {{11, 1}});
  auto tokens = run_plan(e, {0, 1, 2});
  std::vector<uint32_t> depths;
  for (const auto &commit : model->commits) depths.push_back(std::get<3>(commit) - 1);
  std::sort(depths.begin(), depths.end());
  EXPECT(tokens.size() == 8 && (depths == std::vector<uint32_t>{1, 2, 2}), "wrong shared budgets");
  const auto st = stats(e);
  EXPECT(st.layer_drafts == 8 && st.layer_accepted == 5 && st.layer_accepted_1 == 3 &&
         st.layer_accepted_2 == 2 && st.layer_accepted_3 == 0 && st.layer_stop_choice == 3 && st.layer_stop_p == 3,
         "share or depth counters");
  engine_close(e);
}

void lookup_wins() {
  engine_ctx *e = open(1);
  model->fixed_drafts = model->lookup_prompt = true;
  std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  engine_settings settings{};
  settings.max_tokens = 16;
  EXPECT(engine_admit(e, 0, &settings, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "lookup prompt");
  for (size_t i = 0; i < prompt.size(); i++) run_plan(e, {0}, i == 0 ? 8 : 0);
  model->target = {{{13, 1}}, {{14, 1}}, {{15, 1}}, {{8, 1}}};
  const auto tokens = run_plan(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 26, 12}, {0, 27, 13}, {0, 28, 14}, {0, 29, 15}}),
         "model proposals displaced the lookup");
  EXPECT((tokens == std::vector<Row>{{0, 27, 13}, {0, 28, 14}, {0, 29, 15}, {0, 30, 8}}), "lookup tokens");
  const auto st = stats(e);
  EXPECT(st.lookup_runs == 1 && st.lookup_drafts == 3 && st.lookup_accepted == 3 && st.layer_runs == 0,
         "lookup counted as provider drafts");
  engine_close(e);
}

}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  for (Graph g : {Graph::dflash, Graph::dflash_attention}) {
    graph = g;
    single_depth(0);
    single_depth(0, 12);
    single_depth(7);
    single_depth(4);
    join_and_leave(0);
    join_and_leave(7);
    unequal_budgets(0);
    unequal_budgets(7);
  }
  for (Graph g : {Graph::mtp, Graph::dflash}) {
    graph = g;
    unequal_windows(0);
    unequal_windows(15);
    partial_window();
#ifdef ENGINE_TERMINAL_FORK
    if (g == Graph::dflash) {
      terminal_window(false);
      terminal_window(true);
      terminal_window(false, true);
      terminal_window(true, true);
    }
#endif
    unequal_budgets();
    lookup_wins();
  }
  std::puts("draft_round_test: ok");
}
