// Compare TF32 XMX prompt GDN block solves, including continuation state, with the FP64 scalar delta rule.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  if (rt.cards()[0].is_hpg()) return test::no_gpu();
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t D = Q_GDN_D, keys = 2, heads = 4, nch = (2 * keys + heads) * D;
  constexpr uint32_t rows = 208, slots = 5;
  constexpr uint64_t stride = heads * D * D + 16;
  auto floats = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
  float *u = floats(rows * nch), *gb = floats(rows * 2 * heads), *coef = floats(rows * nch);
  float *state = floats(slots * stride), *raw = floats(rows * heads * D);
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));

  std::mt19937 rng(7301);
  std::uniform_real_distribution<float> random(-1.0f, 1.0f);
  for (uint32_t i = 0; i < rows * nch; i++) u[i] = random(rng);
  for (uint32_t t = 0; t < rows; t++) {
    for (uint32_t h = 0; h < 2 * keys; h++) {
      float *v = u + t * nch + h * D;
      double ss = 0;
      for (uint32_t d = 0; d < D; d++) ss += v[d] * v[d];
      for (uint32_t d = 0; d < D; d++) v[d] /= std::sqrt(ss);
    }
    for (uint32_t h = 0; h < heads; h++) {
      gb[t * 2 * heads + h] = t % 73 == 41 ? -120.0f : -0.03f * (1 + random(rng));
      gb[t * 2 * heads + heads + h] = (1 + random(rng)) * 0.5f;
    }
  }
  for (uint32_t i = 0; i < slots * stride; i++) state[i] = random(rng);
  std::vector<double> ref(state, state + slots * stride);
  auto check = [&] {
    std::fill_n(raw, rows * heads * D, -1234.0f);
    std::vector<double> out(rows * heads * D, -1234.0);
    uint32_t max_n = 0;
    for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
      const auto &p = runs[r];
      max_n = std::max(max_n, p.n);
      for (uint32_t t = p.row0; t < p.row0 + p.n; t++) {
        for (uint32_t h = 0; h < heads; h++) {
          const float *q = u + t * nch + (h % keys) * D, *k = q + keys * D;
          double decay = std::exp((double)gb[t * 2 * heads + h]), beta = gb[t * 2 * heads + heads + h];
          for (uint32_t c = 0; c < D; c++) {
            double *s = ref.data() + p.slot * stride + (h * D + c) * D;
            double sk = 0, sq = 0;
            for (uint32_t d = 0; d < D; d++) sk += s[d] * k[d];
            double delta = beta * (u[t * nch + (2 * keys + h) * D + c] - decay * sk);
            for (uint32_t d = 0; d < D; d++) {
              s[d] = decay * s[d] + k[d] * delta;
              sq += q[d] * s[d];
            }
            out[(t * heads + h) * D + c] = sq / std::sqrt((double)D);
          }
        }
      }
    }
    list.launch(lib.get(0, "qwen4_35b_gdn_chunk", "p_gdn_gram_xmx"), {u, nch, gb, keys, heads, runs, coef},
                heads, (max_n + Q_GDN_CHUNK - 1) / Q_GDN_CHUNK, PROMPT_MAX_RUNS, 128);
    list.launch(lib.get(0, "qwen4_35b_gdn_chunk", "p_gdn_chunk_xmx"),
                {u, nch, gb, coef, state, stride, keys, heads, runs, raw},
                heads, D / Q_GDN_COLS, PROMPT_MAX_RUNS, 128);
    list.synchronize();
    for (size_t i = 0; i < out.size(); i++)
      EXPECT(std::abs(raw[i] - out[i]) < 5e-3, "output %zu: %g versus %g", i, raw[i], out[i]);
    for (size_t i = 0; i < ref.size(); i++)
      EXPECT(std::abs(state[i] - ref[i]) < 5e-3, "state %zu: %g versus %g", i, state[i], ref[i]);
  };
  runs[0] = {127, 32, 3, 0};
  runs[1] = {65, 8, 2, 127};
  runs[2] = {1, 0, 1, 192};
  runs[3] = {};
  check();
  runs[0] = {64, 73, 2, 0};
  runs[1] = {129, 159, 3, 64};
  runs[2] = {7, 1, 1, 193};
  check();
  for (void *p : {static_cast<void *>(runs), (void *)raw, (void *)state, (void *)coef, (void *)gb, (void *)u}) rt.free(p);
}
