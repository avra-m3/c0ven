// Qwen Gated DeltaNet: a prompt and its next token against a double precision recurrence.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t T = 27, K = 16, V = 48, D = Q_GDN_D, C = (2 * K + V) * D, O = V * D;
constexpr uint64_t ring_stride = 3 * C, state_stride = O * D;
static_assert(D == 128 && Q_GDN_CONV == 4);

struct Buffer {
  ze::Runtime &rt;
  size_t n;
  float *host, *dev;

  Buffer(ze::Runtime &rt, size_t n)
      : rt(rt), n(n), host(static_cast<float *>(rt.alloc_host(n * sizeof(float)))),
        dev(static_cast<float *>(rt.alloc_device(0, n * sizeof(float)))) {}
  ~Buffer() {
    rt.free(dev);
    rt.free(host);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  void check(ze::List &list, const char *name, const std::vector<double> &ref, double tol) {
    list.copy(host, dev, ref.size() * sizeof(float));
    list.synchronize();
    double worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      double err = std::abs(host[i] - ref[i]);
      EXPECT(err <= tol, "%s[%zu]: got %.9g expected %.9g (tol %.3g)", name, i, host[i], ref[i], tol);
      worst = std::max(worst, err);
    }
    std::printf("%s max abs error %.3g\n", name, worst);
  }
};

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  auto prompt = [&](const char *name) { return lib.get(0, "qwen4exp_prompt", name); };
  auto conv = lib.get(0, "qwen4exp", "gdn_conv");
  auto recur = lib.get(0, "qwen4exp", "gdn_recur");
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  *pp = {};
  pp->n = T;
  pp->pos0 = 5;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  *plan = {};
  plan->nrows = 1;
  plan->rows[0].pos = pp->pos0 + T;

  Buffer m(rt, (T + 1) * C), w(rt, 4 * C), ring(rt, ring_stride), u(rt, T * C);
  Buffer ab(rt, (T + 1) * 2 * V), A(rt, V), dt(rt, V), gb(rt, T * 2 * V);
  Buffer state(rt, state_stride), raw(rt, T * O), norm(rt, D), z(rt, O), out(rt, O);
  Buffer wm(rt, C), scratch(rt, state_stride);
  void *oa = rt.alloc_device(0, O + O / 8);
  std::mt19937 rng(518);
  auto init = [&](Buffer &b, float scale, float bias = 0) {
    for (size_t i = 0; i < b.n; ++i) b.host[i] = bias + scale * ((int)(rng() % 2049) - 1024) / 1024;
    list.copy(b.dev, b.host, b.n * sizeof(float));
  };
  init(m, 1);
  init(w, 0.75f);
  init(ring, 1);
  init(ab, 2);
  init(A, 0.1f, -0.15f);
  init(dt, 0.5f);
  init(state, 0.125f);
  init(norm, 0.5f, 1);
  init(z, 2);
  list.synchronize();
  std::vector<double> history(ring.host, ring.host + ring.n), S(state.host, state.host + state.n);

  auto decode = [&](ze::List &L) {
    L.launch(conv, {m.dev + T * C, w.dev, ring.dev, ring_stride, C, 2 * K, plan, u.dev, wm.dev}, C / D, 1, 1, D);
    L.launch(recur, {u.dev, C, ab.dev + T * 2 * V, A.dev, dt.dev, gb.dev, z.dev, state.dev, state_stride,
                     norm.dev, K, V, plan, out.dev, scratch.dev, oa}, V, 1, 1, 4 * D);
  };
  for (bool step : {false, true}) {
    const uint32_t rows = step ? 1 : T;
    if (step) {
      decode(list);
    } else {
      list.launch(prompt("p_gdn_conv"), {m.dev, w.dev, ring.dev, ring_stride, C, pp, u.dev}, C / 64, T, 1, 64);
      list.launch(prompt("p_gdn_conv_save"), {m.dev, ring.dev, ring_stride, C, pp}, C / 64, 1, 1, 64);
      list.launch(prompt("p_gdn_l2norm"), {u.dev, C, pp}, 2 * K, T, 1, D);
      list.launch(prompt("p_gdn_gates"), {ab.dev, A.dev, dt.dev, V, pp, gb.dev}, 1, T, 1, 64);
      list.launch(lib.get(0, "qwen4exp_gdn", "p_gdn_recur"),
                  {u.dev, C, gb.dev, state.dev, state_stride, K, V, pp, raw.dev}, V * 8, 1, 1, 64);
    }
    std::vector<double> features(rows * C), gates(rows * 2 * V), output(rows * O);
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t t = step ? T : r, pos = pp->pos0 + t;
      double *x = features.data() + r * C;
      for (uint32_t c = 0; c < C; ++c) {
        double mt = m.host[t * C + c], sum = mt * w.host[4 * c + 3];
        for (uint32_t tap = 0; tap < 3; ++tap)
          sum += history[(pos + tap) % 3 * C + c] * w.host[4 * c + tap];
        history[pos % 3 * C + c] = mt;
        x[c] = sum * sigmoid(sum);
      }
      for (uint32_t h = 0; h < 2 * K; ++h) {
        double *a = x + h * D;
        double length = std::sqrt(std::inner_product(a, a + D, a, 1e-6));
        for (uint32_t i = 0; i < D; ++i) a[i] /= length;
      }
      for (uint32_t h = 0; h < V; ++h) {
        const double *q = x + (h % K) * D, *k = q + K * D, *v = x + (2 * K + h) * D;
        const float *a = ab.host + t * 2 * V;
        double g = A.host[h] * std::log1p(std::exp(double(a[h]) + dt.host[h]));
        double decay = std::exp(g), beta = sigmoid(a[V + h]);
        gates[r * 2 * V + h] = g;
        gates[r * 2 * V + V + h] = beta;
        double *y = output.data() + r * O + h * D;
        for (uint32_t j = 0; j < D; ++j) {
          double *col = S.data() + (h * D + j) * D;
          double prediction = decay * std::inner_product(col, col + D, k, 0.0);
          double delta = beta * (v[j] - prediction);
          for (uint32_t i = 0; i < D; ++i) col[i] = decay * col[i] + k[i] * delta;
          y[j] = std::inner_product(col, col + D, q, 0.0) / std::sqrt(double(D));
        }
        if (step) {
          double rms = std::sqrt(std::inner_product(y, y + D, y, 0.0) / D + 1e-6);
          for (uint32_t j = 0; j < D; ++j) y[j] *= norm.host[j] * sigmoid(z.host[h * D + j]) / rms;
        }
      }
    }
    std::printf("%s\n", step ? "decode" : "prompt");
    u.check(list, "conv + L2", features, 2e-6);
    ring.check(list, "conv ring", history, 0);
    gb.check(list, "gates", gates, 1e-6);
    state.check(list, "state", S, 3e-6);
    (step ? out : raw).check(list, step ? "gdn_recur" : "p_gdn_recur", output, step ? 3e-5 : 1e-6);
    if (!step) {
      list.copy(scratch.dev, state.dev, state.n * sizeof(float));
      list.copy(wm.dev, ring.dev + plan->rows[0].pos % 3 * C, C * sizeof(float));
    }
  }

  constexpr unsigned repeats = 64;
  auto *ts = static_cast<uint64_t *>(rt.alloc_host(2 * sizeof(uint64_t)));
  std::array<double, 9> times;
  double warmup = 0;
  {
    ze::List batch(rt, 0, ze::List::regular);
    // Outside a window, decode leaves scratch and wm alone. Restore the prompt's state before each batch.
    batch.copy(state.dev, scratch.dev, state.n * sizeof(float));
    batch.copy(ring.dev + plan->rows[0].pos % 3 * C, wm.dev, C * sizeof(float));
    batch.barrier();
    batch.timestamp(ts);
    batch.barrier();
    for (unsigned i = 0; i < repeats; ++i) decode(batch);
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
  std::printf("gdn_conv + gdn_recur warmup_ms=%.2f batches=%zu pairs/batch=%u us/pair min/median/max=%.3f/%.3f/%.3f\n",
              warmup * 1e3, times.size(), repeats, times.front(), times[times.size() / 2], times.back());
  rt.free(ts);
  rt.free(oa);
  rt.free(plan);
  rt.free(pp);
  return 0;
}
