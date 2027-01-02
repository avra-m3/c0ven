// Level 1 (docs/TESTING.md): the native engine verifies scripted proposals against target logits on the host.
#include <algorithm>
#include <atomic>
#include <cstdint>

#include "api/open_engine.h"
#include "cpu/features.h"
#include "models/shared/dflash_drafter.h"
#include "models/shared/mtp_drafter.h"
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
std::atomic<uint64_t> fake_clock_ns{1'000'000'000ULL};
uint64_t read_fake_clock() { return fake_clock_ns.load(std::memory_order_relaxed); }
void advance_clock_ms(uint64_t ms) { fake_clock_ns.fetch_add(ms * 1'000'000ULL, std::memory_order_relaxed); }

struct RoundModel : test::FakeModel, shared::MtpPasses, shared::DflashPasses {
  LoadInfo shape = FakeModel::info();
  const LoadInfo &info() const override { return shape; }
  explicit RoundModel(const Options &opt) : FakeModel(opt) {
    shape.vocab = 64;
    full_vocabulary = true;
    if (graph == Graph::mtp)
      provider = std::make_unique<shared::MtpDrafter>(*this, opt.slots, opt.max_ctx, info().vocab);
    else {
      using shared::DfFeature;
      const auto feature = graph == Graph::dflash ? DfFeature::layer_mean : DfFeature::attention_input;
      provider = std::make_unique<shared::DflashDrafter>(*this, opt.slots, opt.max_ctx, info().vocab,
                                                         std::span<const uint32_t>{}, feature);
    }
  }
  std::unique_ptr<Drafter> provider;
  std::optional<uint32_t> swap_round(uint32_t, SwapMode mode) override {
    EXPECT(mode != SwapMode::adaptive, "fixed work allowed a skip");
    advance_clock_ms(1);
    return 0;
  }
  bool fixed_drafts = false, lookup_prompt = false, any_window_target = false;
  uint32_t confidence_depth = 0, stop_after = 0;
  int32_t window_pick = 12;
  bool timed = false, slow_windows = false;
  Drafter *drafter() override { return provider.get(); }
  std::vector<std::vector<int32_t>> guesses;
  std::vector<Logits> target;
  std::vector<Logits> proposal;
  std::vector<uint32_t> requested;
  uint32_t full_surcharge = 0;
  std::vector<Row> inputs, successors;
  std::vector<Run> commits;
  std::vector<uint32_t> sources;
  uint32_t df_blocks = 0;

  bool step_fits(const StepIn *, uint32_t n) const override { return n <= STEP_MAX_RUN; }

  std::vector<Logits> step(const StepIn *rows, uint32_t n, bool window, StepInput) override {
    inputs.clear();
    for (uint32_t i = 0; i < n; i++) inputs.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    if (timed) {
      advance_clock_ms(window == slow_windows ? 10 : 1);
      return std::vector<Logits>(n, {{12, 1}});
    }
    if (window) {
      if (confidence_depth) advance_clock_ms(n == 8 ? 30 : 5 + 2 * n);
      else advance_clock_ms(5 + n);
      if (any_window_target) return std::vector<Logits>(n, {{window_pick, 1}});
      EXPECT(n == target.size(), "window has %u rows, expected %zu", n, target.size());
      return target;
    }
    advance_clock_ms(5);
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
  shared::DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                    std::span<const shared::DfBlock> blocks) override {
    sources.clear();
    successors.clear();
    for (const auto &run : runs)
      for (uint32_t k = 0; k < run.n; k++) {
        const uint32_t i = run.row0 + k;
        const StepIn &r = view.rows[i];
        sources.push_back(i);
        successors.emplace_back(r.slot, r.pos, k + 1 < run.n ? view.rows[i + 1].token : run.successor);
      }
    advance_clock_ms(2);
    shared::DfCandidates out;
    df_blocks += blocks.size();
    for (const auto &b : blocks) {
      const auto it = std::find_if(runs.begin(), runs.end(), [&](const auto &r) { return r.sequence.slot == b.slot; });
      EXPECT(it != runs.end(), "decode context and block must share a pass");
      requested.push_back(b.n - 1);
      if (b.n == STEP_MAX_RUN) advance_clock_ms(full_surcharge);
      if (!proposal.empty()) {
        out.push_back(proposal);
        out.back().resize(b.n - 1, {{9, 1}, {10, 1}, {11, 1}});
        continue;
      }
      std::vector<Logits> block{first(b.slot, b.pos - 1, it->row0 + it->n - 1)};
      for (uint32_t k = 1; k + 1 < b.n; k++) block.push_back(later(b.slot, b.pos - 1 + k));
      if (confidence_depth) {
        EXPECT(block.size() == confidence_depth, "shortened the DFlash mask block");
        if (stop_after) {
          for (size_t i = 0; i < block.size(); i++) {
            if (i >= stop_after) block[i] = {{9, 1}, {10, 1}, {11, 1}};
            else if (b.pos == 1) block[i] = {{10, 1}};
            else block[i] = {{10, 1}, {11, 1}};
          }
        } else if (b.pos <= 6) {
          for (size_t i = 0; i < block.size(); i++) {
            if ((b.pos == 2 || b.pos == 3) && i >= 3)
              block[i] = {{9, 1}, {10, 1}, {11, 1}};  // early stop supplies a four-row timing
            else
              block[i] = {{10, 1}, {11, 1}};
          }
        } else {
          // Distinct certain tokens (not consecutive repeats) represent a confident block.
          for (size_t i = 0; i < block.size(); i++) block[i] = {{1 + (int32_t)i, 1}};
        }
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

engine_ctx *open(uint32_t slots, uint32_t draft_max = 3, uint32_t flags = 0, float floor = 0) {
  engine_config c{};
  c.flags = flags;
  c.model_path = "fake";
  c.slots = slots;
  c.draft_max = draft_max;
  c.draft_min_p = floor;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_round_model, read_fake_clock) == ENGINE_OK, "open: %s",
         engine_last_error(nullptr));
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

// Only verification gets shorter. After a run of weak picks the next certain block must still fit in one pass.
void single_depth(uint32_t limit, uint32_t length = 56, uint32_t flags = 0) {
  engine_ctx *e = open(1, limit, flags);
  model->fixed_drafts = true;
  model->confidence_depth = limit ? limit : 7;
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = length;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, 5);  // room for a full window even at the last anchor
  const uint32_t full = limit ? limit : 7;
  const bool trim = !limit && length == 56 && !(flags & ENGINE_CONFIG_FIXED_WORK);
  for (uint32_t i = 0; i < 7; i++) {
    const uint32_t depth = (i == 1 || i == 2 || (trim && i == 5)) ? 3 : full;
    model->target.assign(1 + depth, {{12, 1}});
    if (i == 5) {
      // Seed zero picks 11, 10, 11 at positions 7-9. The fourth target pick is the bonus
      // after a cut, or the replacement for the fourth draft at a fixed depth.
      model->target[0] = model->target[2] = {{11, 1}};
      model->target[1] = {{10, 1}};
      EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, 7, 11}, {0, 8, 10}, {0, 9, 11}, {0, 10, 12}}),
             "lost the accepted prefix or its bonus");
      continue;
    }
    const auto tokens = run_plan(e, {0});
    EXPECT((tokens == std::vector<Row>{{0, i == 6 ? 11u : i + 2, 12}}), "wrong token at round %u", i);
  }
  const auto st = stats(e);
  EXPECT(st.layer_accepted == 3 && st.layer_stop_choice == (trim ? 1u : 0u) &&
         st.layer_stop_max == (trim ? 4u : 5u) && st.layer_stop_p == 2,
         "wrong reasons for stopping at limit %u", limit);
  engine_close(e);
}

// A verifier cut does not change the next DFlash request.
void fixed_request_adaptive_verification() {
  engine_ctx *e = open(1, 0);
  model->full_surcharge = 20;
  model->proposal.assign(7, {{10, 1}, {11, 1}});
  model->confidence_depth = 7;
  model->any_window_target = true;
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = 48;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, 16);
  uint32_t trimmed = 0, full = 0;
  constexpr uint32_t rounds = 40;
  for (uint32_t i = 0; i < rounds; i++) {
    model->window_pick = (int32_t)i + 12;  // Distinct picks keep prompt lookup out of this test.
    EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, i + 2, model->window_pick}}), "wrong target pick at round %u", i);
    if (i >= rounds / 2) {
      trimmed += model->inputs.size() > 1 && model->inputs.size() < STEP_MAX_RUN;
      full += model->inputs.size() == STEP_MAX_RUN;
    }
  }
  EXPECT(model->requested == std::vector<uint32_t>(rounds + 1, 7), "DFlash did not always request seven drafts");
  EXPECT(trimmed > rounds / 4 && full > 0, "expected prefix and full checks, got %u and %u", trimmed, full);
  EXPECT(stats(e).layer_stop_p == 0, "provider stopped at the probability floor");
  engine_close(e);
}

// A cold sampler is certain of the leader even when the unscaled logits give little evidence of a match.
void skip_verification() {
  engine_ctx *e = open(1, 0);
  model->timed = model->slow_windows = true;
  model->proposal = {{{9, 1}, {10, 1}, {11, 1}}};
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 0.01f;
  settings.max_tokens = 32;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, 16);
  run_plan(e, {0});
  run_plan(e, {0});
  model->proposal = {{{11, 1}}};
  for (int i = 0; i < 4; i++) run_plan(e, {0});
  Logits weak{{12, 0.5f}};
  for (int32_t i = 0; i < (int32_t)model->info().vocab; i++)
    if (i != 12) weak.push_back({i, 0});
  model->proposal = {weak};
  run_plan(e, {0});
  const auto before = stats(e);
  EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, 9, 12}}), "plain step lost the target pick");
  EXPECT(model->inputs.size() == 1 && stats(e).undrafted_steps == before.undrafted_steps + 1 &&
             (model->successors == std::vector<Row>{{0, 8, 12}}),
         "the skipped proposal did not advance one confirmed row");
  EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, 10, 12}, {0, 11, 12}}) && model->inputs.size() == 2,
         "the matching omitted pick did not restore verification");
  engine_close(e);
}

// A plain step's pick reveals whether the first prediction below the floor would have matched.
void stop_pick(bool match, float floor = 0, uint32_t depth = 0, uint32_t flags = 0) {
  engine_ctx *e = open(1, depth, flags, floor);
  model->timed = true;
  model->proposal = {{{11, 1}}};
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.max_tokens = 32;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, 16);
  for (int i = 0; i < 3; i++) run_plan(e, {0});
  model->proposal = {{{match ? 12 : 11, 1}, {9, 1}, {10, 1}}};
  run_plan(e, {0});
  run_plan(e, {0});
  model->proposal[0][0].token = 12;
  run_plan(e, {0});
  const auto before = stats(e);
  const auto tokens = run_plan(e, {0});
  const auto after = stats(e);
  if (match && !floor && !depth && !flags) {
    EXPECT((tokens == std::vector<Row>{{0, 8, 12}, {0, 9, 12}}) && model->inputs.size() == 2,
           "missed the stopped prediction or its bonus");
    EXPECT(after.layer_accepted == before.layer_accepted + 1 && after.layer_drafts == before.layer_drafts + 1 &&
               after.layer_stop_choice == before.layer_stop_choice + 1,
           "wrong counters for the extra verification");
  } else {
    EXPECT((tokens == std::vector<Row>{{0, 8, 12}}) && model->inputs.size() == 1 &&
               after.layer_runs == before.layer_runs,
           "ignored the floor or used an unseen match");
  }
  engine_close(e);
}

// At anchors 9..11 the four generated drafts fit in 16 cells but the seven requested do not.
// With a fifth page the same proposal can supply a second timing.
void cold_page_edge(uint32_t pages) {
  engine_ctx *e = open(1, 0);
  model->fixed_drafts = true;
  model->confidence_depth = 7;
  model->stop_after = 4;
  const int32_t prompt = 6;
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = 48;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  run_plan(e, {0}, pages);
  model->target = {{{10, 1}}, {{10, 1}}, {{10, 1}}, {{12, 1}}, {{12, 1}}};
  EXPECT(run_plan(e, {0}).size() == 4, "expected three matches and the replacement");
  model->any_window_target = true;
  for (int i = 0; i < 7; i++) run_plan(e, {0});
  const auto cuts = stats(e).layer_stop_choice;
  EXPECT(pages == 4 ? cuts == 0 : cuts >= 2, "page-edge probes: %u pages, %llu cuts", pages, (unsigned long long)cuts);
  engine_close(e);
}

// Both writers bring full proposals to the join. Their survivor first uses its shared proposal.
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
    model->any_window_target = !limit;
    model->target.assign(8, {{12, 1}});
    for (uint32_t i = 0; i < (s ? 1u : 5u); i++) run_plan(e, {s});
    model->any_window_target = false;
  }

  // The model fits eight rows: three guesses each.
  EXPECT((run_plan(e, {0, 1}) == std::vector<Row>{{0, 7, 12}, {1, 3, 12}}), "join changed the tokens");
  const auto second = std::find_if(model->inputs.begin(), model->inputs.end(),
                                   [](Row r) { return std::get<0>(r) == 1; });
  EXPECT(second - model->inputs.begin() == 4, "wrong split on joining");
  model->target.assign(6, {{12, 1}});
  EXPECT((run_plan(e, {0, 1}) == std::vector<Row>{{0, 8, 12}, {1, 4, 12}}), "pair changed the tokens");
  EXPECT(std::get<0>(model->inputs[2]) == 0 && std::get<0>(model->inputs[3]) == 1, "expected two drafts each");

  EXPECT(engine_release(e, 0) == ENGINE_OK, "release first writer");
  model->target.assign(3, {{12, 1}});
  run_plan(e, {1});  // still holds the shared proposal
  model->any_window_target = !limit;
  for (uint32_t i = 0; i < 5; i++) {
    model->target.assign(8, {{12, 1}});
    EXPECT((run_plan(e, {1}) == std::vector<Row>{{1, 6 + i, 12}}), "wrong survivor token %u", i);
  }
  model->any_window_target = false;
  engine_close(e);
}

// A proposal that stops at the probability floor is still usable when another slot joins.
void short_proposal_join(bool join) {
  engine_ctx *e = open(2, 0);
  constexpr uint32_t depth = 3;
  model->proposal.assign(depth, {{10, 1}, {11, 1}});
  model->confidence_depth = 7;
  model->any_window_target = true;
  const int32_t prompt[] = {6, 7};
  engine_settings settings{};
  settings.temperature = 1;
  settings.max_tokens = 48;
  EXPECT(engine_admit(e, 0, &settings, prompt, 1) == ENGINE_OK, "admit first writer");
  EXPECT((run_plan(e, {0}, 16) == std::vector<Row>{{0, 1, 1}}), "first prompt");
  constexpr uint32_t anchor = 2;
  EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, anchor, 12}}), "first writer did not advance");
  EXPECT(model->inputs.size() == depth + 1 && model->requested.back() == 7,
         "expected a short proposal from a full request");

  EXPECT(engine_admit(e, 1, &settings, prompt, join ? 1 : 2) == ENGINE_OK, "admit second slot");
  if (join) {
    EXPECT((run_plan(e, {1}, 16) == std::vector<Row>{{1, 1, 7}}), "second prompt");
    EXPECT((run_plan(e, {1}) == std::vector<Row>{{1, 2, 12}}), "second writer did not advance");
    EXPECT(model->requested.back() == 7, "second writer did not request seven drafts");
    EXPECT((run_plan(e, {0, 1}) == std::vector<Row>{{0, anchor + 1, 12}, {1, 3, 12}}),
           "joining changed a slot's target pick");
    const auto first = std::find_if(model->inputs.begin(), model->inputs.end(),
                                    [](const Row &r) { return std::get<0>(r) == 1; });
    const auto split = (uint32_t)(first - model->inputs.begin());
    EXPECT(split > 1 && split <= depth + 1 && first != model->inputs.end(),
           "shared window did not respect the held short proposal");
    EXPECT((model->commits == std::vector<Run>{{0, anchor, 0, 1}, {1, 2, split, 1}} &&
            model->successors == std::vector<Row>{{0, anchor, 12}, {1, 2, 12}}),
           "shared commit or confirmation crossed slots");
  } else {
    EXPECT(run_plan(e, {1}, 16).empty(), "second slot is still reading");
    EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, anchor + 1, 12}}),
           "reader changed the writer's target pick");
    EXPECT(model->inputs.size() == depth + 1 && model->requested.back() == 7,
           "reader changed the held verification width or the next draft request");
    EXPECT((model->commits == std::vector<Run>{{0, anchor, 0, 1}} &&
            model->successors == std::vector<Row>{{0, anchor, 12}}),
           "reader changed the writer's commit or confirmation");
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

enum class LookupCase { normal, fixed_depth, short_budget, last_token, slow_window, join };

void lookup_first(LookupCase test) {
  engine_ctx *e = open(2, test == LookupCase::fixed_depth ? 7 : 0);
  model->fixed_drafts = model->lookup_prompt = true;
  model->timed = model->slow_windows = test == LookupCase::slow_window;
  const std::vector<int32_t> phrase{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 12, 13, 14, 15, 0, 1, 2, 3};
  auto prompt = phrase;
  prompt.insert(prompt.end(), phrase.begin(), phrase.end());
  prompt.push_back(0);  // Keep the first match below 12 tokens until the second pick.
  prompt.insert(prompt.end(), phrase.begin(), phrase.begin() + 10);
  engine_settings settings{};
  settings.temperature = 0.8f;
  settings.max_tokens = test == LookupCase::short_budget ? 9 : 16;
  if (test == LookupCase::last_token) settings.max_tokens = 3;
  EXPECT(engine_admit(e, 0, &settings, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "repeated prompt");
  for (size_t i = 0; i < prompt.size(); i++) run_plan(e, {0}, i == 0 ? model->pages_per_slot() : 0);
  // The first DFlash round prices the full window. Its target pick completes both matches.
  model->target.assign(8, {{12, 1}});
  EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, 50, 12}}), "second pick");
  EXPECT((model->successors == std::vector<Row>{{0, 49, 12}}), "DFlash missed the confirmed row");
  if (test == LookupCase::last_token) {
    EXPECT(model->df_blocks == 2, "bypassed drafting with too little room for early lookup");
    engine_step_plan plan{};
    plan.nslots = 1;
    EXPECT(engine_submit(e, &plan) == ENGINE_OK, "submit final step");
    engine_event events[3];
    for (uint32_t i = 0; i < 3; i++) {
      uint32_t n = 0;
      EXPECT(engine_wait(e, 10000) == ENGINE_OK && engine_poll(e, &events[i], 1, &n) == ENGINE_OK && n == 1,
             "missing final event %u", i);
    }
    EXPECT(events[0].kind == ENGINE_EVENT_TOKEN && events[0].token == 12 && events[0].value == 51 &&
               events[1].kind == ENGINE_EVENT_DONE && events[1].value == ENGINE_DONE_LENGTH &&
               events[2].kind == ENGINE_EVENT_STEP,
           "wrong final token or stop reason");
    EXPECT(model->inputs.size() == 8 && stats(e).lookup_runs == 1, "changed the terminal lookup window");
    engine_close(e);
    return;
  }
  if (test != LookupCase::normal && test != LookupCase::join) {
    EXPECT(model->df_blocks == 2, "unexpected DFlash bypass in case %d", (int)test);
    engine_close(e);
    return;
  }
  EXPECT(model->df_blocks == 1, "requested a redundant block");
  if (test == LookupCase::join) {
    model->any_window_target = true;
    EXPECT(engine_admit(e, 1, &settings, phrase.data(), 1) == ENGINE_OK, "join");
    run_plan(e, {1}, model->pages_per_slot());
    run_plan(e, {1});
    run_plan(e, {0, 1});
    EXPECT(model->inputs.size() > 2 && std::get<0>(model->inputs[1]) == 1, "held lookup leaked into a shared round");
  } else {
    model->target.assign(8, {{8, 1}});
    EXPECT((run_plan(e, {0}) == std::vector<Row>{{0, 51, 8}}), "target failed to reject the lookup");
    const auto st = stats(e);
    EXPECT(st.lookup_drafts == 7 && st.lookup_accepted == 0 && st.layer_runs == 1, "wrong source");
    EXPECT(model->df_blocks == 2 && (model->successors == std::vector<Row>{{0, 50, 8}}), "DFlash did not resume");
  }
  engine_close(e);
}

void fixed_work(bool slow_windows) {
  engine_ctx *e = open(1, 3, ENGINE_CONFIG_SWAPS | ENGINE_CONFIG_FIXED_WORK);
  model->timed = model->fixed_drafts = true;
  model->slow_windows = slow_windows;
  // The sampled 12 completes a repeat with seven known successors. With only single rows timed,
  // adaptive prices favour three drafts instead. The target rejects the first guess each time.
  const int32_t prompt[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3,
                            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  engine_settings settings{};
  settings.max_tokens = 16;
  EXPECT(engine_admit(e, 0, &settings, prompt, std::size(prompt)) == ENGINE_OK, "fixed prompt");
  for (size_t i = 0; i < std::size(prompt); i++) run_plan(e, {0}, i == 0 ? model->pages_per_slot() : 0);
  for (uint32_t i = 0; i < 9; i++) {
    run_plan(e, {0});
    const auto st = stats(e);
    EXPECT(model->inputs.size() == (i ? 4 : 8), "fixed window %u had %zu rows", i, model->inputs.size());
    EXPECT(st.swap_rounds_skipped == 0, "fixed work deferred window %u", i);
    EXPECT(st.swap_rounds == 1 + (i + 1) / 4, "wrong swap schedule at window %u", i);
  }
  // Leave the queue empty past the engine's 100 ms idle threshold.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT(stats(e).idle_rounds == 0, "fixed work ran idle swaps");
  engine_close(e);
}

}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  for (Graph g : {Graph::dflash, Graph::dflash_attention}) {
    graph = g;
    for (auto test : {LookupCase::normal, LookupCase::fixed_depth, LookupCase::short_budget,
                      LookupCase::last_token, LookupCase::slow_window, LookupCase::join})
      lookup_first(test);
    single_depth(0);
    single_depth(0, 12);
    single_depth(0, 56, ENGINE_CONFIG_FIXED_WORK);
    single_depth(7);
    single_depth(4);
    fixed_request_adaptive_verification();
    skip_verification();
    stop_pick(true);
    stop_pick(false);
    stop_pick(true, 0.5f);
    stop_pick(true, 0, 7);
    stop_pick(true, 0, 0, ENGINE_CONFIG_FIXED_WORK);
    cold_page_edge(4);
    cold_page_edge(5);
    join_and_leave(0);
    join_and_leave(7);
    short_proposal_join(true);
    short_proposal_join(false);
    unequal_budgets(0);
    unequal_budgets(7);
  }
  for (Graph g : {Graph::mtp, Graph::dflash}) {
    graph = g;
    unequal_windows(0);
    unequal_windows(15);
    partial_window();
    unequal_budgets();
    lookup_wins();
    fixed_work(false);
    fixed_work(true);
  }
  std::puts("draft_round_test: ok");
}
