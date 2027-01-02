// A stalled exchange across several decode plans, with shared expert movement and a host model in place of the cards.
#include <chrono>
#include <future>
#include <stdexcept>

#include "api/open_engine.h"
#include "cpu/features.h"
#include "draft_plan.h"
#include "fake_model.h"
#include "models/shared/expert_movement.h"

namespace {

using namespace engine;
using namespace std::chrono_literals;
using shared::ExpertMovement;
using shared::SwapGate;
using shared::SwapKind;

struct ExchangeModel : test::FakeModel {
  using FakeModel::FakeModel;
  std::promise<void> release;
  ExpertMovement work;
  uint32_t plan = 0;
  bool started = false;

  bool swaps_ready() const override { return work.ready(); }
  bool swaps_settled() const override { return work.succeeded() && plan == 0; }
  std::optional<uint32_t> swap_round(uint32_t, SwapMode mode) override {
    SwapGate gate;
    gate.include(work, false);
    if (gate.defer(mode)) return std::nullopt;
    work.join_swap();
    if (!started && mode == SwapMode::adaptive) {
      started = true;
      work.start_swap(SwapKind::exchange, [this] {
        EXPECT(release.get_future().wait_for(10s) == std::future_status::ready, "decode waited for the exchange");
        plan = 7;
      });
      return 0;
    }
    return std::exchange(plan, 0);
  }
};

ExchangeModel *model;
std::unique_ptr<Model> open_exchange(const std::string &, const Options &opt) {
  auto m = std::make_unique<ExchangeModel>(opt);
  model = m.get();
  return m;
}

void decode() {
  engine_config c{};
  c.flags = ENGINE_CONFIG_SWAPS;
  c.model_path = "fake";
  c.slots = 1;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_exchange) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  engine_settings settings{};
  settings.max_tokens = 24;
  const int32_t prompt = 6;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  // This model has no prompt chunks. The first exchange is due on the fourth decode plan.
  for (int i = 0; i < 4; i++) test::run_plan(e, {0}, i == 0 ? 16 : 0);
  engine_stats first{}, busy{}, done{};
  EXPECT(engine_read_stats(e, &first) == ENGINE_OK && first.swap_rounds == 1, "no round after four plans");
  for (int i = 0; i < 5; i++) EXPECT(test::run_plan(e, {0}).size() == 1, "no token while busy");
  EXPECT(engine_read_stats(e, &busy) == ENGINE_OK && busy.swap_rounds_skipped == 2 && busy.swap_rounds == 1 &&
             busy.swaps == 0 && busy.swap_ns == first.swap_ns,
         "skipped rounds counted as work");
  model->release.set_value();
  while (!model->swaps_ready()) std::this_thread::yield();
  test::run_plan(e, {0});
  EXPECT(engine_read_stats(e, &done) == ENGINE_OK && done.swap_rounds_skipped == 2 && done.swaps == 7,
         "the next plan missed the ready exchange");
  engine_close(e);
}

void failed_read() {
  ExpertMovement work;
  work.start_swap(SwapKind::exchange, [] { throw std::runtime_error("read failed"); });
  while (!work.ready()) std::this_thread::yield();
  EXPECT(!work.succeeded(), "a failed exchange looked settled");
  try {
    work.join_swap();
    EXPECT(false, "applied a failed exchange");
  } catch (const std::runtime_error &) {
  }
  work.drain();
  work.start_swap(SwapKind::exchange, [] {});
  work.join_swap();
  EXPECT(work.succeeded(), "wake kept the previous read error");
}

void groups() {
  std::promise<void> release;
  auto wait = release.get_future().share();
  ExpertMovement exchange, other;
  exchange.start_swap(SwapKind::exchange, [wait] { wait.wait(); });
  SwapGate gate;
  gate.include(exchange, false);
  gate.include(other, false);
  EXPECT(gate.defer(SwapMode::adaptive), "waited for an exchange");
  EXPECT(!gate.defer(SwapMode::fixed) && !gate.defer(SwapMode::idle), "skipped a required round");
  gate.include(other, true);
  EXPECT(!gate.defer(SwapMode::adaptive), "ignored a short KV margin on another group");
  for (auto kind : {SwapKind::refill, SwapKind::eviction}) {
    other.start_swap(kind, [] {});
    for (bool first : {true, false}) {
      SwapGate mixed;
      mixed.include(first ? other : exchange, false);
      mixed.include(first ? exchange : other, false);
      EXPECT(!mixed.defer(SwapMode::adaptive), "skipped a capacity change");
    }
    other.join_swap();
  }
  release.set_value();
  while (!exchange.ready()) std::this_thread::yield();
  SwapGate ready;
  ready.include(exchange, false);
  EXPECT(!ready.defer(SwapMode::adaptive), "skipped a finished exchange");
  exchange.join_swap();
}

void moving() {
  std::promise<void> release;
  ExpertMovement work;
  work.start_move([wait = release.get_future()] { wait.wait(); });
  work.start_swap(SwapKind::exchange, [] {});
  SwapGate gate;
  gate.include(work, false);
  EXPECT(gate.defer(SwapMode::adaptive), "ignored a busy arena move");
  release.set_value();
  work.drain();
  EXPECT(work.ready() && !work.has_swap(), "shutdown left a worker");
}

}  // namespace

int main() {
  groups();
  moving();
  failed_read();
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  decode();
  std::printf("swap_work_test: ok\n");
}
