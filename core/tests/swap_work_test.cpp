// A stalled exchange across several decode plans, with the Qwen workers and a host model in place of the cards.
#include <chrono>
#include <future>
#include <stdexcept>

#include "api/open_engine.h"
#include "cpu/features.h"
#include "draft_plan.h"
#include "fake_model.h"
#include "models/shared/qwen-family/swap_work.h"

namespace {

using namespace engine;
using namespace std::chrono_literals;
using qwen_family::SwapWork;

struct ExchangeModel : test::FakeModel {
  using FakeModel::FakeModel;
  SwapWork work;
  std::promise<void> release;
  uint32_t plan = 0;
  bool started = false;

  bool swaps_ready() const override { return work.ready(); }
  bool swaps_settled() const override { return plan == 0; }
  std::optional<uint32_t> swap_round(uint32_t, SwapMode mode) override {
    if (!work.join_round(mode, false)) return std::nullopt;
    if (!started && mode == SwapMode::adaptive) {
      started = true;
      work.prepare(true, [this] {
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
  SwapWork work;
  work.prepare(true, [] { throw std::runtime_error("read failed"); });
  while (!work.ready()) std::this_thread::yield();
  EXPECT(work.failed(), "a failed exchange looked settled");
  try {
    work.join_round(SwapMode::adaptive, false);
    EXPECT(false, "applied a failed exchange");
  } catch (const std::runtime_error &) {
  }
  work.discard();
  work.prepare(true, [] {});
  work.join();
  EXPECT(!work.failed(), "wake kept the previous read error");
}

void must_wait(SwapMode mode, bool kv_short, bool exchange, bool shutdown) {
  SwapWork work;
  std::promise<void> release;
  auto gate = release.get_future().share();
  bool moved = false, prepared = false;
  work.move([&] {
    gate.wait();
    moved = true;
  });
  work.prepare(exchange, [&] {
    gate.wait();
    prepared = true;
  });
  std::promise<void> entering;
  auto joined = std::async(std::launch::async, [&] {
    entering.set_value();
    if (shutdown)
      work.join();  // the sleep and destructor path
    else
      EXPECT(work.join_round(mode, kv_short), "skipped required work");
  });
  entering.get_future().wait();
  EXPECT(joined.wait_for(20ms) == std::future_status::timeout, "returned before the workers finished");
  release.set_value();
  joined.get();
  EXPECT(work.ready() && moved && prepared, "unfinished buffers after join");
}

}  // namespace

int main() {
  must_wait(SwapMode::adaptive, true, true, false);
  must_wait(SwapMode::adaptive, false, false, false);
  must_wait(SwapMode::fixed, false, true, false);
  must_wait(SwapMode::idle, false, true, false);
  failed_read();
  must_wait(SwapMode::adaptive, false, true, true);
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  decode();
  std::printf("swap_work_test: ok\n");
}
