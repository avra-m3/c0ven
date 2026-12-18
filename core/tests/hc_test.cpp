// Level 3: Qwen's step and prompt hyper-connections against double precision equations.
// One GPU reads both cards' partial sums. No model file is needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t E = Q_EMBD, S = Q_HC, D = S * E, stride = Q_HC_LR + S;
constexpr uint32_t rows = 3, width = 4, count = width * D;
static_assert(S == 4 && E == 2560);
constexpr float untouched = -99.0f;
constexpr uint16_t poison = 0x7fc0;

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float bf16(uint16_t bits) {
  uint32_t u = (uint32_t)bits << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Allow half a storage ulp on top of the f32 arithmetic error.
void check(const char *name, uint32_t i, double got, double ref, double rounding = 0) {
  double tol = 1e-5 + rounding * std::fabs(ref);
  EXPECT(std::fabs(got - ref) <= tol, "%s[%u]: got %.9g, expected %.9g (tol %.3g)", name, i, got, ref, tol);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List L(rt, 0, ze::List::immediate);
  auto step = [&](const char *name) { return lib.get(0, "qwen4exp", name); };
  auto prompt = [&](const char *name) { return lib.get(0, "qwen4exp_prompt", name); };
  std::vector<void *> buffers;
  auto alloc = [&](size_t bytes) {
    buffers.push_back(rt.alloc_host(bytes));
    return buffers.back();
  };
  auto floats = [&](size_t n) { return static_cast<float *>(alloc(n * sizeof(float))); };
  auto words = [&](size_t n) { return static_cast<uint16_t *>(alloc(n * sizeof(uint16_t))); };
  auto *plan = static_cast<StepPlan *>(alloc(sizeof(StepPlan)));
  *plan = {};
  plan->nrows = rows;
  for (uint32_t r = 0; r < rows; r++) plan->rows[r].slot = r;
  auto *pp = static_cast<PromptPlan *>(alloc(sizeof(PromptPlan)));
  *pp = {rows, 0, 0, 0};

  float *embed = floats(width * E), *R = floats(count), *gamma = floats(D), *a = floats(count);
  float *n = floats(count), *rr = floats(width * S), *x = floats(width * E);
  float *inj = floats(width * S), *padded = floats(width * stride), *partials = floats(2 * STEP_MAX_ROWS * E);
  uint16_t *p0 = words(width * E), *p1 = words(width * E), *ah = words(count), *nb = words(count);
  uint16_t *xh = words(width * E), *xb = words(width * E);
  std::vector<float> initial(count);
  std::mt19937 rng(37);
  // Multiples of 1/1024 in [-1, 1] survive the prompt's half conversion exactly.
  auto sample = [&]() { return ((int)(rng() % 2049) - 1024) / 1024.0f; };
  for (uint32_t i = 0; i < D; i++) gamma[i] = 1 + 0.75f * sample();
  for (uint32_t i = 0; i < count; i++) {
    initial[i] = sample() * (0.25f + (i / E) % S);
    a[i] = sample() * 4;
    ah[i] = ggml_fp32_to_fp16(a[i]);
  }
  std::fill_n(padded, width * stride, untouched);
  std::fill_n(partials, 2 * STEP_MAX_ROWS * E, untouched);
  for (uint32_t r = 0; r < width; r++) {
    for (uint32_t s = 0; s < S; s++) padded[r * stride + s] = inj[r * S + s] = sample() * 8;
    for (uint32_t i = r * E; i < (r + 1) * E; i++) {
      embed[i] = sample();
      partials[i] = sample();
      partials[STEP_MAX_ROWS * E + i] = sample();
      p0[i] = ggml_fp32_to_fp16(partials[i]);
      p1[i] = ggml_fp32_to_fp16(partials[STEP_MAX_ROWS * E + i]);
    }
  }

  for (bool prefill : {false, true}) {
    std::fill_n(R, count, untouched);
    if (prefill)
      L.launch(prompt("p_hc_init"), {embed, pp, R}, D / 64, width, 1, 64);
    else
      L.launch(step("hc_init"), {embed, plan, R}, D / 64, width, 1, 64);
    L.synchronize();
    for (uint32_t j = 0; j < count; j++) {
      float ref = j / D < rows ? embed[(j / D) * E + j % E] : untouched;
      EXPECT(R[j] == ref, "%shc_init[%u]: got %g, expected %g", prefill ? "p_" : "", j, R[j], ref);
    }

    // A split prompt owns rows starting at 1. Both plans end before the last launched row.
    const uint32_t lo = prefill ? 1 : 0, hi = width;
    for (uint32_t cards : {1u, 2u}) {
      const uint32_t pitch = STEP_MAX_ROWS;
      auto *second = cards == 2 ? p1 : nullptr;
      std::vector<double> residual(initial.begin(), initial.end()), norm(count), inv(width * S), mix(width * E);
      for (uint32_t r = lo; r < rows; r++) {
        for (uint32_t s = 0; s < S; s++) {
          uint32_t stream = r * S + s, base = stream * E;
          double gain = 2 * sigmoid(inj[stream] / 4.0);
          double ss = 0;
          for (uint32_t i = 0; i < E; i++) {
            uint32_t k = r * E + i;
            double y = partials[k];
            if (cards == 2) y += partials[pitch * E + k];
            residual[base + i] += gain * y;
            ss += residual[base + i] * residual[base + i];
          }
          inv[stream] = 1 / std::sqrt(ss / E + 1e-6);
          for (uint32_t i = 0; i < E; i++) {
            uint32_t k = r * E + i;
            norm[base + i] = residual[base + i] * inv[stream] * gamma[s * E + i];
            mix[k] += norm[base + i] * sigmoid(a[k * S + s]) / 4;
          }
        }
      }

      for (bool fused : {false, true}) {
        std::printf("%s, %u partials, %s\n", prefill ? "prompt" : "step", cards, fused ? "fused" : "separate");
        std::copy(initial.begin(), initial.end(), R);
        std::fill_n(n, count, untouched);
        std::fill_n(nb, count, poison);
        std::fill_n(rr, width * S, untouched);
        if (prefill) {
          if (fused) {
            L.launch(prompt("p_hc_combine_norm"), {p0, second, inj, gamma, pp, R, rr, nb, lo, hi}, S, hi - lo, 1, 256);
          } else {
            L.launch(prompt("p_hc_combine"), {p0, second, inj, pp, R, lo, hi}, E / 64, hi - lo, 1, 64);
            L.synchronize();
            L.launch(prompt("p_hc_norm"), {R, gamma, pp, rr, nb, lo, hi}, S, hi - lo, 1, 256);
          }
        } else if (fused) {
          L.launch(step("hc_combine_norm"), {partials, cards, pitch, padded, stride, gamma, plan, R, n, nb}, S, width,
                   1, 256);
        } else {
          L.launch(step("hc_combine"), {partials, cards, pitch, padded, stride, plan, R}, E / 64, width, 1, 64);
          L.synchronize();
          L.launch(step("rms_norm"), {R, gamma, plan, n, nb}, S, width, 1, 256);
        }
        L.synchronize();
        for (uint32_t j = 0; j < count; j++) {
          if (j / D < lo || j / D >= rows) {
            EXPECT(R[j] == initial[j] && nb[j] == poison && n[j] == untouched && rr[j / E] == untouched,
                   "write outside plan at %u", j);
            continue;
          }
          check("residual", j, R[j], residual[j]);
          check("norm bf16", j, bf16(nb[j]), norm[j], 1.0 / 256);
          if (!prefill) check("norm", j, n[j], norm[j]);
          if (prefill && j % E == 0) check("inverse RMS", j / E, rr[j / E], inv[j / E]);
        }
        if (fused) continue;
        std::fill_n(x, width * E, untouched);
        std::fill_n(xh, width * E, poison);
        std::fill_n(xb, width * E, poison);
        if (prefill)
          L.launch(prompt("p_hc_mix"), {R, rr, gamma, ah, pp, xh, xb, lo, hi, nullptr, nullptr}, E / 256, hi - lo, 1,
                   64);
        else
          L.launch(step("hc_mix"), {n, a, plan, x}, E / 64, width, 1, 64);
        L.synchronize();
        for (uint32_t k = 0; k < width * E; k++) {
          if (k / E < lo || k / E >= rows) {
            EXPECT(x[k] == untouched && xh[k] == poison && xb[k] == poison, "mix outside plan at %u", k);
          } else if (prefill) {
            check("p_hc_mix fp16", k, ggml_fp16_to_fp32(xh[k]), mix[k], 1.0 / 2048);
            check("p_hc_mix bf16", k, bf16(xb[k]), mix[k], 1.0 / 256);
          } else {
            check("hc_mix", k, x[k], mix[k]);
          }
        }
      }
    }
  }
  for (void *p : buffers) rt.free(p);
  std::printf("hc_test: ok\n");
  return 0;
}
