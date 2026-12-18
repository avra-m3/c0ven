// Qwen's prompt and decode routers against a CPU sort and a double-precision softmax of the winners.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t random_rows = 257, rows = random_rows + 8;

std::vector<float> inputs(uint32_t experts) {
  std::mt19937 rng(719);
  std::vector<float> logits(rows * (experts + 1));
  for (uint32_t r = 0; r < rows; ++r) {
    auto *x = logits.data() + r * (experts + 1);
    for (uint32_t e = 0; e < experts; ++e) x[e] = (int(rng() % 65537) - 32768) / 4096.f;
    x[experts] = 65536.f;  // The shared gate must never enter the ranking or the softmax.
  }
  auto row = [&](uint32_t i) { return logits.data() + (random_rows + i) * (experts + 1); };
  std::fill_n(row(0), experts, -3.f);
  for (uint32_t e = 0; e < experts; ++e) row(1)[e] = e % 2 ? 0.f : -0.f;
  row(2)[experts - 1] = 32768.f;
  for (uint32_t e = 0; e < experts; ++e) row(3)[e] = -32768.f + e / 16.f;
  // A tied cutoff on either side of each sub-group's two-candidates-per-lane limit.
  for (uint32_t i = 0; i < 3; ++i) {
    auto *x = row(4 + i);
    for (uint32_t j = 0; j < 32 + 16 * i; ++j) x[(j * 37) % experts] = j < 7 ? 12.f : 10.f;
  }
  // A single lane wins repeatedly, exhausting its three-entry queue even with only 256 experts.
  std::fill_n(row(7), experts, -8.f);
  for (uint32_t e = 15; e < experts; e += 32) row(7)[e] = e / 128.f;
  return logits;
}

void check(const char *name, bool prompt, uint32_t r, const float *x, uint32_t experts, const int *ids,
           const float *weights) {
  std::vector<int> order(experts);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    // Only prompt canonicalises signed zero. Decode ranks +0 ahead of -0.
    if (!prompt && x[a] == x[b]) return std::signbit(x[a]) < std::signbit(x[b]);
    return x[a] > x[b];
  });
  std::array<double, Q_USED> prob;
  double sum = 0;
  for (int k = 0; k < Q_USED; ++k) {
    prob[k] = std::exp(double(x[order[k]]) - x[order[0]]);
    sum += prob[k];
  }
  for (int k = 0; k < Q_USED; ++k) {
    double want = prob[k] / sum;
    EXPECT(ids[k] == order[k] && std::abs(weights[k] - want) <= 1e-7 + 2e-6 * want,
           "%s experts=%u row=%u rank=%d got (%d, %.9g) expected (%d, %.9g)", name, experts, r, k, ids[k],
           weights[k], order[k], want);
  }
}

template <class Launch>
void benchmark(ze::Runtime &rt, const char *name, uint32_t experts, uint32_t n, Launch launch) {
  constexpr unsigned repeats = 64;
  auto *ts = static_cast<uint64_t *>(rt.alloc_host(2 * sizeof(uint64_t)));
  std::array<double, 9> times;
  double warmup = 0;
  {
    ze::List batch(rt, 0, ze::List::regular);
    batch.timestamp(ts);
    batch.barrier();
    for (unsigned i = 0; i < repeats; ++i) launch(batch, n);
    batch.barrier();
    batch.timestamp(ts + 1);
    batch.close();
    const auto &card = rt.cards()[0];
    auto run = [&] {
      batch.execute();
      batch.synchronize();
      auto ticks = (ts[1] - ts[0]) & card.timestamp_mask;
      EXPECT(ticks && card.timer_hz, "invalid device timestamps");
      return double(ticks) / card.timer_hz;
    };
    while (warmup < 0.2) warmup += run();
    for (auto &t : times) t = run() * 1e6 / repeats;
  }
  std::sort(times.begin(), times.end());
  std::printf("%s experts=%u rows=%u warmup_ms=%.2f batches=%zu launches/batch=%u us/launch min/median/max="
              "%.3f/%.3f/%.3f\n",
              name, experts, n, warmup * 1e3, times.size(), repeats, times.front(), times[times.size() / 2],
              times.back());
  rt.free(ts);
}

void run(ze::Runtime &rt, ze::Library &lib, uint32_t experts) {
  ze::List list(rt, 0, ze::List::immediate);
  auto decode = lib.get(0, experts == 512 ? "qwen4exp" : "qwen4exp_e256", "router");
  auto prompt = lib.get(0, experts == 512 ? "qwen4exp_prompt" : "qwen4exp_prompt_e256", "p_router");
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  *plan = {};
  *pp = {};
  auto logits = inputs(experts);
  std::vector<int> map(experts), ids(rows * Q_USED);
  std::iota(map.begin(), map.end(), 0);
  std::vector<float> weights(rows * Q_USED);
  auto *rl = static_cast<float *>(rt.alloc_device(0, logits.size() * sizeof(float)));
  void *slot_map = rt.alloc_device(0, experts * sizeof(int));
  void *out = rt.alloc_device(0, ids.size() * sizeof(int));
  void *w = rt.alloc_device(0, weights.size() * sizeof(float));
  void *slots = rt.alloc_device(0, STEP_MAX_ROWS * Q_USED * sizeof(int));
  void *nmiss = rt.alloc_device(0, STEP_MAX_ROWS * sizeof(uint32_t));
  list.copy(rl, logits.data(), logits.size() * sizeof(float));
  list.copy(slot_map, map.data(), experts * sizeof(int));
  for (bool prefill : {false, true}) {
    const char *name = prefill ? "p_router" : "router";
    auto launch = [&](ze::List &L, uint32_t n, uint32_t first = 0) {
      if (prefill) {
        L.launch(prompt, {rl, pp, out, w}, (n + 3) / 4, 1, 1, 128);
      } else {
        // Without miss jobs the router never reads the block input.
        void *x = nullptr, *jobs = nullptr;
        auto *input = rl + first * (experts + 1);
        L.launch(decode, {input, slot_map, x, out, w, slots, nmiss, jobs, plan}, n, 1, 1, 16);
      }
    };
    for (uint32_t first = 0; first < rows;) {
      uint32_t n = prefill ? rows : std::min<uint32_t>(STEP_MAX_ROWS, rows - first);
      if (prefill) pp->n = n;
      else plan->nrows = n;
      std::fill_n(ids.data(), n * Q_USED, -1);
      std::fill_n(weights.data(), n * Q_USED, -1.f);
      list.copy(out, ids.data(), n * Q_USED * sizeof(int));
      list.copy(w, weights.data(), n * Q_USED * sizeof(float));
      launch(list, n, first);
      list.copy(ids.data(), out, n * Q_USED * sizeof(int));
      list.copy(weights.data(), w, n * Q_USED * sizeof(float));
      list.synchronize();
      for (uint32_t i = 0; i < n; ++i)
        check(name, prefill, first + i, logits.data() + (first + i) * (experts + 1), experts, ids.data() + i * Q_USED,
              weights.data() + i * Q_USED);
      first += n;
    }
    std::printf("%s experts=%u rows=%u OK\n", name, experts, rows);
    uint32_t n = prefill ? random_rows : 1;
    if (prefill) pp->n = n;
    else plan->nrows = n;
    benchmark(rt, name, experts, n, launch);
  }
  for (void *p : {slot_map, out, w, slots, nmiss}) rt.free(p);
  rt.free(rl);
  rt.free(pp);
  rt.free(plan);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  for (uint32_t experts : {512u, 256u}) run(rt, lib, experts);
  return 0;
}
