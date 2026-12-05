// Level 1 (docs/TESTING.md): the native engine verifies scripted proposals against target logits on the host.
#include <tuple>

#include "api/open_engine.h"
#include "cpu/features.h"
#include "fake_model.h"
#include "test_util.h"

namespace {

using namespace engine;
using Logits = std::vector<Candidate>;
using Row = std::tuple<uint32_t, uint32_t, int32_t>;  // slot, absolute position, token
using Run = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // slot, position, original row, count

struct RoundModel : test::FakeModel {
  using FakeModel::FakeModel;
  std::vector<std::vector<int32_t>> guesses;
  std::vector<Logits> target;
  std::vector<Row> inputs, successors;
  std::vector<Run> commits;
  std::vector<uint32_t> sources;

  bool drafting() const override { return true; }
  uint32_t draft_max_default() const override { return 3; }
  uint32_t draft_max_cap() const override { return 3; }

  std::vector<Logits> step(const StepIn *rows, uint32_t n, bool window, StepInput) override {
    inputs.clear();
    for (uint32_t i = 0; i < n; i++) inputs.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    if (window) {
      EXPECT(n == target.size(), "window has %u rows, expected %zu", n, target.size());
      return target;
    }
    EXPECT(n == 1 && rows[0].pos < 2, "expected a priming step");
    return {{{(int32_t)(6 * rows[0].slot + rows[0].pos + 1), 1}}};
  }
  void commit(uint32_t slot, uint32_t pos, uint32_t n) override { commits = {{slot, pos, 0, n}}; }
  void commit_runs(const CommitRun *runs, uint32_t n) override {
    commits.clear();
    for (uint32_t i = 0; i < n; i++) commits.emplace_back(runs[i].slot, runs[i].pos0, runs[i].row0, runs[i].n);
  }

  std::vector<Logits> mtp_catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                   const uint32_t *from) override {
    sources.clear();
    successors.clear();
    for (uint32_t i = 0; i < n; i++) {
      sources.push_back(from ? from[i] : i);
      successors.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    }
    std::vector<Logits> out;
    for (uint32_t i : keep) {
      const StepIn &r = rows[i];
      if (r.pos == 0) out.push_back({});
      else if (r.pos == 1) out.push_back({{guesses.at(r.slot).at(0), 1}});
      // Use the source row itself for the next proposal, so a compacted row index reads the wrong value.
      else out.push_back({target.at(sources.at(i)).front()});
    }
    return out;
  }
  Logits mtp_draft(uint32_t slot, uint32_t pos, int32_t, uint32_t) override {
    const auto &g = guesses.at(slot);
    return target.empty() && pos >= 2 && pos - 1 < g.size() ? Logits{{g[pos - 1], 1}} : Logits{};
  }
  std::vector<Logits> mtp_drafts(const StepIn *, uint32_t n, const uint32_t *) override {
    return std::vector<Logits>(n);
  }
};

RoundModel *model;
std::unique_ptr<Model> open_round_model(const std::string &, const Options &opt) {
  auto m = std::make_unique<RoundModel>(opt);
  model = m.get();
  return m;
}

std::vector<Row> run(engine_ctx *e, std::initializer_list<uint32_t> slots, bool map = false) {
  engine_step_plan plan{};
  std::vector<engine_page_change> pages;
  for (uint32_t s : slots) {
    plan.slots[plan.nslots++] = s;
    if (map)
      for (uint32_t j = 0; j < 2; j++) pages.push_back({s, j, 2 * s + j, 0, 0});
  }
  plan.npages = (uint32_t)pages.size();
  plan.pages = pages.data();
  EXPECT(engine_submit(e, &plan) == ENGINE_OK, "submit: %s", engine_last_error(e));
  std::vector<Row> tokens;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < until) {
    engine_wait(e, 100);
    engine_event ev[32];
    uint32_t n = 0;
    EXPECT(engine_poll(e, ev, 32, &n) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < n; i++) {
      const auto &v = ev[i];
      if (v.kind == ENGINE_EVENT_TOKEN) tokens.emplace_back(v.slot, v.value, v.token);
      else if (v.kind == ENGINE_EVENT_STEP) return tokens;
      else EXPECT(v.kind == ENGINE_EVENT_PROMPT, "unexpected event %u: %s", v.kind, engine_last_error(e));
    }
  }
  throw std::runtime_error("plan did not finish");
}

struct Writer {
  std::vector<int32_t> guesses;
  engine_settings settings{};
};

engine_ctx *prime(std::initializer_list<Writer> writers) {
  engine_config c{};
  c.model_path = "fake";
  c.slots = (uint32_t)writers.size();
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_round_model) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  uint32_t s = 0;
  const int32_t prompt = 6;
  // Prime each writer alone so its guesses do not depend on measured round times.
  for (auto w : writers) {
    model->guesses.push_back(std::move(w.guesses));
    w.settings.max_tokens = 32;
    EXPECT(engine_admit(e, s, &w.settings, &prompt, 1) == ENGINE_OK, "admit %u", s);
    run(e, {s}, true);
    run(e, {s});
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

void unequal_windows(int32_t poison) {
  engine_ctx *e = prime({{{3, 4, 5}}, {{9}, seeded()}});
  // Slot 0 is greedy. Slot 1 penalises its anchor 8, draws 9 and then penalises the newly accepted 9.
  model->target = {{{12, 1.2f}, {3, 1}}, {{poison, 1}}, {{poison, 1}}, {{poison, 1}},
                   {{8, 2}, {10, 1}, {9, 1}}, {{9, 3}, {11, 1}}};
  auto tokens = run(e, {0, 1});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 3}, {0, 4, 4}, {0, 5, 5}, {1, 2, 8}, {1, 3, 9}}),
         "anchor and guesses differ");
  EXPECT((tokens == std::vector<Row>{{0, 3, 12}, {1, 3, 9}, {1, 4, 11}}), "wrong replacement or bonus token");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 1}, {1, 2, 4, 2}}), "wrong commit ranges");
  EXPECT((model->sources == std::vector<uint32_t>{0, 4, 5}), "catch-up did not read original rows");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 12}, {1, 2, 9}, {1, 3, 11}}), "wrong confirmed successors");

  model->target = {{{12, 1}}, {{10, 1}}, {{9, 1}}, {{14, 1}}};
  tokens = run(e, {0, 1});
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
  auto tokens = run(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 4}, {0, 4, 5}, {0, 5, 6}}), "wrong proposals");
  EXPECT((tokens == std::vector<Row>{{0, 3, 4}, {0, 4, 7}}), "wrong penalised target samples");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 2}}), "partial commit");
  EXPECT((model->sources == std::vector<uint32_t>{0, 1}), "partial catch-up");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 4}, {0, 3, 7}}), "wrong partial successors");
  engine_close(e);
}

}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  unequal_windows(0);
  unequal_windows(15);
  partial_window();
  std::puts("draft_round_test: ok");
}
