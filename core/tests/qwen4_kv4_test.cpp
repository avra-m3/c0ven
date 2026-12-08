// Qwen4 KV4: a CPU reference for the transform, cache precision and attention on a permuted page table.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;
using qwen4::kv4_precise;
using qwen4::kv4_ring_cell;
using Vec = std::array<float, 256>;

static Vec transform(Vec x) {
  for (int b = 1; b < 128; b *= 2)
    for (int i = 0; i < 256; ++i)
      if (!(i & b)) {
        float a = x[i], c = x[i + b];
        x[i] = a + c;
        x[i + b] = a - c;
      }
  for (auto &v : x) v /= std::sqrt(128.f);
  return x;
}

static float fp16(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

static Vec stored(Vec v, bool hot) {
  if (hot) {
    for (auto &x : v) x = fp16(x);
  } else {
    for (int i = 0; i < 256; i += 32) {
      float s = 0;
      for (int j = 0; j < 32; ++j) s = std::max(s, std::abs(v[i + j]));
      s /= 7;
      for (int j = 0; j < 32; ++j) v[i + j] = s ? fp16(s) * std::nearbyint(v[i + j] / s) : 0;
    }
  }
  return v;
}

int main(int argc, char **) {
  constexpr uint32_t n = 161, npp = 48, nkv = 1, nq = 1;
  std::array<Vec, n + 16> values{};
  std::mt19937 gen(616);
  for (auto &row : values)
    for (auto &x : row) x = std::uniform_real_distribution<float>(-1, 1)(gen);
  auto v = transform(values[0]), inverse = transform(v), q = stored(v, false);
  for (int j = 0; j < 256; ++j) {
    EXPECT(std::abs(inverse[j] - values[0][j]) < 1e-5f, "self-inverse transform");
    EXPECT(std::abs(q[j] - v[j]) < 0.2f, "block quantization error");
  }
  EXPECT(kv4_precise(150, 0) && !kv4_precise(150, 22) && kv4_precise(150, 23), "precision boundary");
  for (uint32_t pos = n - KV4_RECENT; pos < n; ++pos)
    for (uint32_t spec = n; spec < n + STEP_MAX_ROWS; ++spec)
      EXPECT(kv4_ring_cell(0, pos) != kv4_ring_cell(0, spec), "unaccepted rows must not evict committed history");
  if (argc > 1) return 0;
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List l(rt, 0, ze::List::immediate);
  auto buf = [&]<class T>(T *, size_t count) {
    auto p = static_cast<T *>(rt.alloc_host(sizeof(T) * count));
    std::memset(p, 0, sizeof(T) * count);
    return p;
  };
  auto F = [&](size_t z) { return buf((float *)nullptr, z); };
  auto U = [&](size_t z) { return buf((uint32_t *)nullptr, z); };
  auto B = [&](size_t z) { return buf((uint8_t *)nullptr, z); };
  auto *Q = F(n * 512), *K = F(n * 256), *V = F(n * 256), *norm = F(256), *out = F(n * 256);
  auto *kc = B(npp * 4 * KV4_HEAD), *vc = B(npp * 4 * KV4_HEAD), *ring = B(KV4_ENTRIES * KV4_ENTRY), *oa = B(n * 288);
  auto *pt = U(npp), *ppos = U(n * 4), *counts = U(n), *cells = U(n * 2051);
  auto *prompt = buf((PromptPlan *)nullptr, PROMPT_MAX_RUNS);
  auto *step = buf((StepPlan *)nullptr, 1);
  auto *sr = buf((qwen4::SlotRope *)nullptr, 1);
  auto *o16 = buf((uint16_t *)nullptr, n * 256);
  for (uint32_t i = 0; i < npp; ++i) pt[i] = npp - 1 - i;
  std::fill_n(norm, 256, 1.f);
  auto kernel = [&](const char *name) { return lib.get(0, "qwen4_35b_kv4", name); };
  auto run = [&](uint32_t first, uint32_t rows, bool prefill) {
    std::memset(Q, 0, rows * 512 * sizeof(float));
    std::memset(K, 0, rows * 256 * sizeof(float));
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t pos = first + r;
      Q[r * 512 + 80] = 1;
      K[r * 256 + 80] = 1;
      std::copy(values[pos].begin(), values[pos].end(), V + r * 256);
      uint32_t *cs = cells + r * 2051;
      uint32_t m = 0;
      for (uint32_t a : {0u, 4u, 30u, first ? first - 1 : 0u, pos})
        if (a <= pos && std::find(cs, cs + m, a) == cs + m) cs[m++] = a;
      counts[r] = m;
      if (!prefill) step->rows[r] = {0, pos, 0, 0};
    }
    step->nrows = rows;
    prompt[0] = {rows, first, 0, 0};
    StepPlan *sp = prefill ? nullptr : step;
    PromptPlan *pp = prefill ? prompt : nullptr;
    l.launch(kernel("kv4_prep"),
             {Q, K, V, norm, norm, nq, nkv, kc, vc, pt, npp, sp, pp, sr, ppos, n * 4, 1.f, 0u, 0u}, 2, rows, 1, 256);
    l.launch(kernel("kv4_attend"),
             {Q, K, V, kc, vc, ring, pt, npp, nq, nkv, cells, counts, sp, pp, out, oa, prefill ? o16 : nullptr}, 1,
             rows, 1, 256);
    l.launch(kernel("kv4_publish"), {K, V, ring, nkv, sp, pp, pt, npp, kc, vc}, 1, rows, 1, 256);
    l.synchronize();
    // All keys share a unit impulse outside RoPE. Its rotated non-zero entries quantize at the scale's endpoint.
    for (uint32_t r = 0; r < rows; ++r) {
      Vec mean{};
      for (uint32_t j = 0; j < counts[r]; ++j) {
        uint32_t pos = cells[r * 2051 + j];
        auto ref = stored(transform(values[pos]), pos < 4 || first + r - pos < 128);
        for (uint32_t d = 0; d < 256; ++d) mean[d] += ref[d] / counts[r];
      }
      mean = transform(mean);
      for (uint32_t d = 0; d < 256; ++d) {
        float got = prefill ? ggml_fp16_to_fp32(o16[r * 256 + d]) : out[r * 256 + d];
        EXPECT(std::abs(got - 0.5f * mean[d]) < 0.002f, "row %u dim %u: got %g, expected %g", first + r, d, got,
               0.5f * mean[d]);
      }
    }
  };
  run(0, n, true);
  run(n, 8, false);
  for (uint32_t r = n + 1; r < n + 8; ++r)
    for (auto &x : values[r]) x = -x;
  run(n + 1, 7, false);
}
