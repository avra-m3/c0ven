// Nano prompt and decode kernels against scalar references with synthetic inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <random>
#include <vector>

#include "activation.h"
#include "load/mxfp8.h"
#include "moe_tile.h"
#include "nemochonk_reference.h"
#include "step.h"
#include "step/width.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

template <typename T>
static T *host(ze::Runtime &rt, size_t count) {
  auto *p = static_cast<T *>(rt.alloc_host(count * sizeof(T)));
  std::fill_n(p, count, T{});
  return p;
}

static void check_attention(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t heads, bool fp8) {
  constexpr uint32_t width = 256, budget = 2048, pages = budget / KV_PAGE_CELLS;
  constexpr uint32_t lengths[] = {1, 63, 64, 65, 67, 129, 2048};
  constexpr uint32_t rows = std::size(lengths);
  const uint32_t size = rows * heads * width;
  auto *step = host<StepPlan>(rt, 1);
  auto *prompt = host<PromptPlan>(rt, 1);
  auto *pt = host<uint32_t>(rt, pages);
  auto *cells = host<uint32_t>(rt, rows * budget);
  auto *counts = host<uint32_t>(rt, rows);
  auto *q = host<ggml_bf16_t>(rt, size), *qt = host<ggml_bf16_t>(rt, size);
  auto *k = host<ggml_bf16_t>(rt, budget * width), *v = host<ggml_bf16_t>(rt, budget * width);
  auto *kc = host<uint8_t>(rt, budget * 264), *vc = host<uint8_t>(rt, budget * 264);
  auto *decode = host<ggml_bf16_t>(rt, size), *prefill = host<ggml_bf16_t>(rt, size);
  auto *part = host<float>(rt, rows * heads * (budget / 64) * (width + 2));
  step->nrows = prompt->n = rows;
  for (uint32_t p = 0; p < pages; ++p) pt[p] = pages - 1 - p;
  for (uint32_t i = 0; i < budget; ++i) {
    const auto cell = fp8 ? i : kv_cell(pt[i / KV_PAGE_CELLS], i);
    k[cell * width] = ggml_fp32_to_bf16(i == 64 ? 1.f : 0.f);
    for (uint32_t d = 0; d < width; ++d)
      v[cell * width + d] = ggml_fp32_to_bf16((i < 64 ? 1.f : -1.f) * (d % 3 ? -1.f : 1.f));
  }
  for (uint32_t r = 0; r < rows; ++r) {
    counts[r] = lengths[r];
    step->rows[r].pos = counts[r] - 1;
    for (uint32_t i = 0; i < counts[r]; ++i) cells[r * budget + i] = i;
    for (uint32_t h = 0; h < heads; ++h)
      q[(r * heads + h) * width] = ggml_fp32_to_bf16(h % 2 ? 32.f : 0.f);
  }
  auto kernel = [&](const char *name) { return lib.get(0, "attention_bf16", name); };
  if (fp8) {
    const void *none = nullptr;
    auto *store = host<PromptPlan>(rt, 1);
    store->n = budget;
    list.launch(kernel("attn_store_fp8"), {k, v, kc, vc, pt, pages, store, none}, budget, 1, 1, width);
    list.launch(kernel("p_attn_fp8"), {q, pt, kc, vc, heads, 1u, cells, counts, prompt, prefill, none, pages},
                heads / 8, rows, 1, width);
    list.launch(kernel(heads == 8 ? "attn_split8_fp8" : "attn_split_fp8"),
                {q, kc, vc, pt, pages, heads, 1u, cells, counts, step, part}, 1, rows, heads, width);
    list.synchronize();
    const auto peak = kv_cell(pt[64 / KV_PAGE_CELLS], 64) * 264;
    EXPECT(kc[peak] == 0x78 && kc[peak + 256] == 119, "expected 1 as 256 x 2^-8");
    EXPECT(vc[peak] == 0xf8 && vc[peak + 1] == 0x78 && vc[peak + 263] == 119, "signed FP8 values");
    rt.free(store);
  } else {
    list.launch(kernel("attn_transpose"), {q, qt}, heads, rows, 1, width);
    const uint32_t g_rows = 8u / (heads / 8u);
    list.launch(kernel("p_attn_xmx"), {qt, pt, k, v, heads, heads, 1u, cells, counts, prompt, prefill, pages, budget},
                1, (rows + g_rows - 1u) / g_rows, 1, width);
    list.launch(kernel(heads == 8 ? "attn_split8" : "attn_split"),
                {q, k, v, pt, pages, heads, 1u, cells, counts, step, part}, 1, rows, budget / 64, width);
  }
  list.launch(kernel(heads == 8 ? "attn_merge8" : "attn_merge"), {heads, counts, step, part, decode},
              heads, rows, 1, width);
  list.synchronize();
  // Even heads have uniform scores. Odd heads put their maximum in the second 64-cell block.
  auto bf = [](float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); };
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t h = 0; h < heads; ++h) {
      const double peak = h % 2 ? std::exp(2.) : 1.;
      const double sum = lengths[r] + (lengths[r] > 64 ? peak - 1. : 0.);
      double result = 0.;
      for (uint32_t i = 0; i < lengths[r]; ++i)
        result += bf((i == 64 ? peak : 1.) / sum) * (i < 64 ? 1. : -1.);
      for (uint32_t d = 0; d < width; ++d) {
        const float want = bf(d % 3 ? -result : result);
        const uint32_t j = (r * heads + h) * width + d;
        const float a = ggml_bf16_to_fp32(prefill[j]), b = ggml_bf16_to_fp32(decode[j]);
        EXPECT(a == want && b == want, "n=%u head=%u/%u d=%u prompt=%g decode=%g expected=%g",
               lengths[r], h, heads, d, a, b, want);
      }
    }
  rt.free(step);
  rt.free(prompt);
  rt.free(pt);
  rt.free(cells);
  rt.free(counts);
  rt.free(q);
  rt.free(qt);
  rt.free(k);
  rt.free(v);
  rt.free(kc);
  rt.free(vc);
  rt.free(part);
  rt.free(decode);
  rt.free(prefill);
}

static void check_pack(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t heads = 2, rows = 67, k = 128, v = 64, updates = 3;
  constexpr uint32_t q = heads * k, channels = q + updates * (q + heads * v), packed = heads * (2 * k + v);
  auto *x = host<ggml_bf16_t>(rt, rows * channels);
  auto *taps = host<ggml_bf16_t>(rt, 4 * channels);
  auto *history = host<ggml_bf16_t>(rt, 3 * channels);
  auto *gb = host<float>(rt, rows * heads * (1 + updates));
  auto *gb3 = host<float>(rt, rows * updates * 2 * heads);
  auto *out = host<uint16_t>(rt, rows * updates * packed);
  for (uint32_t c = 0; c < channels; ++c) taps[4 * c + 3] = ggml_fp32_to_bf16(1.f);
  // Alternate large and small norms, rotating the active subgroups at every step.
  for (uint32_t t = 0; t < rows; ++t)
    for (uint32_t c = 0; c < (1 + updates) * q; ++c)
      if ((c / 32 + t) % 4 <= t % 4) x[t * channels + c] = ggml_fp32_to_bf16(t % 2 ? 8.f : 1.f);

  for (int repeat = 0; repeat < 4; ++repeat) {
    std::fill_n(out, rows * updates * packed, 0x7e00);
    list.launch(lib.get(0, "gdp_chunk", "p_gdp_conv_pack_wy"),
                {x, taps, taps + 4 * q, taps + 4 * (1 + updates) * q, history, gb, heads, rows, out, gb3},
                channels / k, (rows + 63) / 64, 1, 64);
    list.synchronize();
    for (uint32_t t = 0; t < rows; ++t) {
      // With equal nonzero activations, each normalized component is 1/sqrt(active) to FP16 precision.
      const auto unit = ggml_fp32_to_fp16(1.f / std::sqrt(float(32 * (1 + t % 4))));
      for (uint32_t s = 0; s < updates; ++s)
        for (uint32_t c = 0; c < 2 * q; ++c) {
          const bool active = (c >= q || s == updates - 1) && (c / 32 + t) % 4 <= t % 4;
          const auto got = out[(t * updates + s) * packed + c];
          EXPECT(got == (active ? unit : 0), "packed Q/K row %u update %u channel %u: %g", t, s, c,
                 ggml_fp16_to_fp32(got));
        }
    }
  }
  rt.free(x);
  rt.free(taps);
  rt.free(history);
  rt.free(gb);
  rt.free(gb3);
  rt.free(out);
}

// Random BF16 values in [-1, 1), the same on every run.
static ggml_bf16_t *noise(ze::Runtime &rt, size_t count, uint32_t seed) {
  auto *p = host<ggml_bf16_t>(rt, count);
  std::mt19937 rng(seed);
  for (size_t i = 0; i < count; ++i) p[i] = ggml_fp32_to_bf16(float(rng() % 4096) / 2048.f - 1.f);
  return p;
}

static void near(const char *what, size_t i, double got, double want, double tolerance) {
  EXPECT(std::abs(got - want) <= tolerance, "%s[%zu]: %.9g, expected %.9g", what, i, got, want);
}

// docs/TESTING.md: max absolute error / max absolute reference, with exact zeros for a zero tensor.
static void check_fp32(const char *what, const float *got, const std::vector<double> &want) {
  double peak = 0;
  for (double x : want) peak = std::max(peak, std::abs(x));
  for (size_t i = 0; i < want.size(); ++i) near(what, i, got[i], want[i], 1e-5 * peak);
}

// Alternating signs have zero mean and unit variance. LayerNorm plus a 0.75 bias
// rounds to -0.25 or 1.75, including the highest finite E4M3FN code.
static void check_fp8_index(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t rows = 17, length = 19, pages = 6;
  auto *pt = host<uint32_t>(rt, pages);
  for (uint32_t i = 0; i < pages; ++i) pt[i] = pages - 2 - (i & ~1u) + i % 2;
  auto *q = noise(rt, rows * 512, 114), *weights = noise(rt, rows * 4, 115);
  auto *x = host<ggml_bf16_t>(rt, length * 128);
  auto *w = host<ggml_bf16_t>(rt, 128), *b = host<ggml_bf16_t>(rt, 128);
  auto *keys = host<uint8_t>(rt, pages / 2 * KV_PAGE_CELLS * 132);
  auto *score = host<float>(rt, rows * length), *prompt = host<float>(rt, rows * length);
  auto sign = [](uint32_t t, uint32_t d) { return (d & (1u << (t % 5))) ? 1.f : -1.f; };
  for (uint32_t t = 0; t < length; ++t)
    for (uint32_t d = 0; d < 128; ++d) x[t * 128 + d] = ggml_fp32_to_bf16(sign(t, d));
  std::fill_n(w, 128, ggml_fp32_to_bf16(1.f));
  std::fill_n(b, 128, ggml_fp32_to_bf16(.75f));
  auto kernel = [&](const char *name) { return lib.get(0, "index_bf16", name); };
  const void *none = nullptr;
  for (uint32_t card : {0u, 1u}) {
    std::fill_n(score, rows * length, -1.f);
    std::fill_n(prompt, rows * length, -1.f);
    list.launch(kernel("index_norm_fp8"), {x, w, b, keys, pt, pages, 0u, 0u, 2u, card, none}, length, 1, 1, 128);
    list.launch(kernel("index_scores_fp8"), {q, keys, weights, pt, pages, 0u, length, score, 2u, card, none},
                1, rows, 1, 64);
    list.launch(kernel("index_scores_xmx_fp8"), {q, keys, weights, pt, pages, 0u, rows, length, prompt, 2u, card},
                1, (rows + 15) / 16, 1, 64);
    list.synchronize();
    std::vector<double> expected(rows * length, -1.);
    uint32_t local = 0;
    for (uint32_t t = 0; t < length; ++t) {
      if (t / KV_PAGE_CELLS % 2 != card) continue;
      const auto *key = keys + kv_cell(pt[t / KV_PAGE_CELLS] / 2, t) * 132;
      for (uint32_t d = 0; d < 128; ++d)
        EXPECT(key[d] == (sign(t, d) > 0 ? 0x7e : 0xe8) && key[128 + d / 32] == 119,
               "wrong FP8 index code or scale at %u,%u", t, d);
      for (uint32_t r = 0; r < rows; ++r) {
        double result = 0.;
        for (uint32_t h = 0; h < 4; ++h) {
          double dot = 0.;
          for (uint32_t d = 0; d < 128; ++d)
            dot += ggml_bf16_to_fp32(q[(r * 4 + h) * 128 + d]) * (sign(t, d) + .75);
          result += .5 * ggml_bf16_to_fp32(weights[r * 4 + h]) * std::max(0., dot / std::sqrt(128.));
        }
        expected[r * length + local] = result;
      }
      ++local;
    }
    check_fp32("index_scores_fp8", score, expected);
    check_fp32("index_scores_xmx_fp8", prompt, expected);
  }
  for (void *p : {(void *)pt, (void *)q, (void *)weights, (void *)x, (void *)w, (void *)b, (void *)keys,
                  (void *)score, (void *)prompt})
    rt.free(p);
}

// BF16 encodings increase with magnitude on each side of zero. Both zeros have rank zero.
static void check_bf16(const char *what, size_t i, ggml_bf16_t got, ggml_bf16_t want) {
  auto rank = [](ggml_bf16_t x) { return x.bits & 0x8000 ? -(x.bits & 0x7fff) : int(x.bits); };
  const float a = ggml_bf16_to_fp32(got), b = ggml_bf16_to_fp32(want);
  EXPECT(std::isfinite(a) && std::isfinite(b) && std::abs(rank(got) - rank(want)) <= 1,
         "%s[%zu]: %.9g, expected %.9g within one BF16 ULP", what, i, a, b);
}

static void near(const char *what, size_t count, const ggml_bf16_t *got, const ggml_bf16_t *want) {
  for (size_t i = 0; i < count; ++i) check_bf16(what, i, got[i], want[i]);
}

// Integer multiples of a power of two through 15 survive E4M3 packing exactly.
// Leave the reference in logical order while the cache permutes pages.
static void check_fp8_prompt(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t heads) {
  constexpr uint32_t lengths[] = {1, 15, 16, 17, 255, 256, 257, 1025, 2047, 2048};
  constexpr uint32_t rows = std::size(lengths), width = 256, budget = 2048, span = 2 * budget;
  constexpr uint32_t pages = span / KV_PAGE_CELLS;
  const uint32_t size = rows * heads * width;
  auto *store = host<PromptPlan>(rt, 1), *prompt = host<PromptPlan>(rt, 1);
  store->n = span;
  prompt->n = rows;
  auto *pt = host<uint32_t>(rt, pages), *counts = host<uint32_t>(rt, rows);
  auto *cells = host<uint32_t>(rt, rows * budget);
  for (uint32_t p = 0; p < pages; ++p) pt[p] = (73 * p + 38) % pages;
  for (uint32_t r = 0; r < rows; ++r) {
    counts[r] = lengths[r];
    for (uint32_t i = 0; i < counts[r]; ++i) cells[r * budget + i] = 2 * i + r % 2;
  }
  auto *q = noise(rt, size, 116);
  auto *k = host<ggml_bf16_t>(rt, span * width), *v = host<ggml_bf16_t>(rt, span * width);
  std::mt19937 rng(117);
  for (uint32_t i = 0; i < span * width; ++i) {
    const float unit = std::ldexp(1.f, -4 - int(i / 32 % 3));
    k[i] = ggml_fp32_to_bf16((int(rng() % 31) - 15) * unit);
    v[i] = ggml_fp32_to_bf16((1 + rng() % 15) * (i % 2 ? -unit : unit));
  }
  auto *kc = host<uint8_t>(rt, span * 264), *vc = host<uint8_t>(rt, span * 264);
  auto *out = host<ggml_bf16_t>(rt, size);
  auto *out32 = host<float>(rt, size);
  auto kernel = [&](const char *name) { return lib.get(0, "attention_bf16", name); };
  const void *none = nullptr;
  list.launch(kernel("attn_store_fp8"), {k, v, kc, vc, pt, pages, store, none}, span, 1, 1, width);
  list.launch(kernel("p_attn_fp8"), {q, pt, kc, vc, heads, 1u, cells, counts, prompt, out, none, pages},
              heads / 8, rows, 1, width);
  list.launch(kernel("p_attn_fp8"), {q, pt, kc, vc, heads, 1u, cells, counts, prompt, none, out32, pages},
              heads, rows, 1, width);
  list.synchronize();
  std::vector<double> reference(size), scores(budget);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t h = 0; h < heads; ++h) {
      const auto base = (r * heads + h) * width;
      double sum = 0.;
      for (uint32_t i = 0; i < counts[r]; ++i) {
        const auto offset = cells[r * budget + i] * width;
        double dot = 0.;
        for (uint32_t d = 0; d < width; ++d)
          dot += ggml_bf16_to_fp32(q[base + d]) * ggml_bf16_to_fp32(k[offset + d]);
        scores[i] = std::exp(dot / 16.);
        sum += scores[i];
      }
      double rounded[width]{};
      for (uint32_t i = 0; i < counts[r]; ++i) {
        const auto offset = cells[r * budget + i] * width;
        const double p = scores[i] / sum, bf = nano_ref::bf(p);
        for (uint32_t d = 0; d < width; ++d) {
          const float value = ggml_bf16_to_fp32(v[offset + d]);
          reference[base + d] += p * value;
          rounded[d] += bf * value;
        }
      }
      for (uint32_t d = 0; d < width; ++d)
        check_bf16("p_attn_fp8", base + d, out[base + d], ggml_fp32_to_bf16(rounded[d]));
    }
  check_fp32("p_attn_fp8 FP32", out32, reference);
  for (void *p : {(void *)store, (void *)prompt, (void *)pt, (void *)counts, (void *)cells, (void *)q, (void *)k,
                  (void *)v, (void *)kc, (void *)vc, (void *)out, (void *)out32})
    rt.free(p);
}

static void check_mxfp8(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t n = 71, k = 256, rows = 77, live = 5, stride = n + 1;
  auto *w = noise(rt, n * k, 101), *x = noise(rt, rows * k, 102);
  auto *packed = host<uint8_t>(rt, n * k + n * k / 32);
  std::vector<float> scales(n * k / 32);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = std::ldexp(1.f, int(i % 11) - 9);
  const std::span source(reinterpret_cast<uint8_t *>(w), n * k * 2);
  const std::span qscale(reinterpret_cast<const uint8_t *>(scales.data()), scales.size() * 4);
  mxfp8_pack(source, qscale, {packed, n * k}, {packed + n * k, n * k / 32});
  mxfp8_roundtrip(source, qscale);
  auto *x32 = host<float>(rt, live * k);
  for (uint32_t i = 0; i < live * k; ++i) x32[i] = ggml_bf16_to_fp32(x[i]) + 1e-4f;
  auto *counts = host<uint32_t>(rt, 2);
  counts[0] = live;
  counts[1] = rows;
  auto *mv = host<float>(rt, 8 * stride), *ordered = host<float>(rt, 8 * stride);
  auto *prompt = host<float>(rt, rows * stride), *peer = host<float>(rt, rows * stride);
  auto *hidden = host<ggml_bf16_t>(rt, rows * stride);
  auto *wide = host<float>(rt, live * n);
  const void *none = nullptr;
  auto kernel = [&](const char *name) { return lib.get(0, "mxfp8", name); };
  list.launch(kernel("gemm_mxfp8"), {packed, n, k, x, counts + 1, prompt, stride, none, peer, 0u},
              (n + 63) / 64, (rows + 63) / 64, 1, 64);
  list.launch(kernel("gemm_mxfp8"), {packed, n, k, x, counts + 1, none, stride, hidden, none, 3u},
              (n + 63) / 64, (rows + 63) / 64, 1, 64);
  for (uint32_t split : {1u, 8u})
    list.launch(kernel("mv_mxfp8_ks"), {packed, n, k, x, counts, split == 1 ? ordered : mv, stride,
                                        none, none, 0u, split}, (n + 15) / 16, 1, 1, 16 * split);
  list.launch(kernel("matvec_mxfp8"), {packed, n, k, x32, live, wide}, (n + 3) / 4, 1, 1, 64);
  list.synchronize();
  std::vector<double> ref(rows * stride), ref32(live * n);
  for (uint32_t t = 0; t < rows; ++t)
    for (uint32_t c = 0; c < n; ++c) {
      const auto i = t * stride + c;
      for (uint32_t j = 0; j < k; ++j) {
        const double weight = ggml_bf16_to_fp32(w[c * k + j]);
        ref[i] += ggml_bf16_to_fp32(x[t * k + j]) * weight;
        if (t < live) ref32[t * n + c] += x32[t * k + j] * weight;
      }
      EXPECT(prompt[i] == peer[i], "MXFP8 peer mismatch %u", i);
      if (t < live) EXPECT(ordered[i] == prompt[i], "MXFP8 replay mismatch %u", i);
      check_bf16("MXFP8 activation", i, hidden[i], ggml_fp32_to_bf16(softcapped_relu2(prompt[i])));
    }
  check_fp32("MXFP8 prompt", prompt, ref);
  check_fp32("MXFP8 FP32 input", wide, ref32);
  ref.resize(live * stride);
  check_fp32("MXFP8 split", mv, ref);
  EXPECT(mv[live * stride] == 0.f, "MXFP8 wrote beyond live rows");
  for (void *p : {w, x, hidden}) rt.free(p);
  for (void *p : {x32, mv, ordered, prompt, peer, wide}) rt.free(p);
  rt.free(packed);
  rt.free(counts);
}

// Both the single-reader kernel and the two-reader kernel with its second reader disabled.
static void check_connection(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t width = 3072, streams = 3, rows = 2;
  auto *a = noise(rt, rows * streams * width, 1), *b = noise(rt, rows * streams * width, 1);
  auto *writer = noise(rt, streams, 2), *retention = noise(rt, streams, 3), *reader = noise(rt, streams, 4);
  auto *block = noise(rt, rows * width, 5), *gamma = noise(rt, width, 6);
  auto *na = host<ggml_bf16_t>(rt, rows * width), *nb = host<ggml_bf16_t>(rt, rows * width);
  std::vector<ggml_bf16_t> residual(a, a + rows * streams * width), norm(rows * width);
  for (uint32_t r = 0; r < rows; ++r)
    nano_ref::connection(width, streams, &residual[r * streams * width], writer, retention, .5, block + r * width,
                         reader, gamma, 1e-5, &norm[r * width]);
  const void *none = nullptr;
  list.launch(lib.get(0, "common_r8", "hc_write_read_norm_1"),
              {a, width, streams, writer, retention, .5f, block, reader, gamma, 1e-5f, na}, rows, 1, 1, 256);
  list.launch(lib.get(0, "common_r8", "hc_write_read_norm_bf16"),
              {b, width, streams, writer, retention, .5f, block, reader, gamma, 1e-5f, nb, none, none, none},
              rows, 1, 1, 256);
  list.synchronize();
  near("residual", residual.size(), a, residual.data());
  near("norm", norm.size(), na, norm.data());
  near("two-reader residual", residual.size(), b, residual.data());
  near("two-reader norm", norm.size(), nb, norm.data());
  near("residual parity", residual.size(), a, b);
  near("norm parity", norm.size(), na, nb);
  for (void *p : {a, b, writer, retention, reader, block, gamma, na, nb}) rt.free(p);
}

// Each projection is a separate tensor, including the partial tiles of the decay and beta projections.
static void check_projections(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t decay, uint32_t beta) {
  constexpr uint32_t k = 256, rows = 3, split = 8, parts = 6;
  const uint32_t n[parts] = {64, 96, 32, 48, decay, beta};
  const uint32_t stride = n[0] + n[1] + n[2];
  constexpr float sentinel = -1024.f;
  auto *x = noise(rt, 8 * k, 10);
  auto *count = host<uint32_t>(rt, 1);
  *count = rows;
  ggml_bf16_t *w[parts], *half[parts];
  float *full[parts], *wide[parts];
  const void *none = nullptr;
  uint32_t groups = 0, qkv_groups = 0;
  for (uint32_t i = 0; i < parts; ++i) {
    w[i] = noise(rt, n[i] * k, 11 + i);
    half[i] = host<ggml_bf16_t>(rt, 8 * n[i]);
    full[i] = host<float>(rt, 8 * n[i]);
    wide[i] = host<float>(rt, 8 * n[i]);
    std::fill_n(half[i], 8 * n[i], ggml_fp32_to_bf16(sentinel));
    std::fill_n(full[i], 8 * n[i], sentinel);
    std::fill_n(wide[i], 8 * n[i], sentinel);
    const uint32_t tiles = (n[i] + 15) / 16;
    groups += tiles;
    if (i < 3) qkv_groups += tiles;
    list.launch(lib.get(0, "common_r8", "mv_xmx_bf16_ks"),
                {w[i], n[i], k, k, x, count, full[i], n[i], 0u, 1.f, split, half[i], n[i], none}, tiles, 1, 1,
                16 * split);
  }
  auto *projected = host<ggml_bf16_t>(rt, 8 * stride);
  list.launch(lib.get(0, "common_r8", "mv_xmx_bf16_ks_gdp6"),
              {w[0], n[0], w[1], n[1], w[2], n[2], w[3], n[3], w[4], n[4], w[5], n[5], k, x, count, split, projected,
               stride, wide[3], wide[4], wide[5]},
              groups, 1, 1, 16 * split);
  ggml_bf16_t *qkv[3];
  for (uint32_t i = 0; i < 3; ++i) qkv[i] = host<ggml_bf16_t>(rt, 8 * n[i]);
  list.launch(lib.get(0, "common_r8", "mv_xmx_bf16_ks_qkv"),
              {w[0], n[0], w[1], n[1], w[2], n[2], k, x, count, split, qkv[0], qkv[1], qkv[2]}, qkv_groups, 1, 1,
              16 * split);
  list.synchronize();
  for (uint32_t i = 0, first = 0; i < parts; first += n[i++]) {
    std::vector<double> product(rows * n[i]);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t c = 0; c < n[i]; ++c) {
        const uint32_t at = r * n[i] + c;
        for (uint32_t j = 0; j < k; ++j)
          product[at] += double(ggml_bf16_to_fp32(w[i][c * k + j])) * ggml_bf16_to_fp32(x[r * k + j]);
        const auto want = ggml_fp32_to_bf16(product[at]);
        check_bf16("BF16 product", at, half[i][at], want);
        if (i < 3) {
          check_bf16("six products", at, projected[r * stride + first + c], want);
          check_bf16("three products", at, qkv[i][at], want);
        }
      }
    check_fp32("product", full[i], product);
    if (i >= 3) {
      check_fp32("six products", wide[i], product);
      // The fused dispatch uses the same split and reduction order.
      EXPECT(std::equal(full[i], full[i] + product.size(), wide[i]), "projection %u differs when fused", i);
    }
    for (uint32_t j = rows * n[i]; j < 8 * n[i]; ++j)
      EXPECT(full[i][j] == sentinel && wide[i][j] == sentinel && ggml_bf16_to_fp32(half[i][j]) == sentinel,
             "projection %u wrote beyond its last row at %u", i, j);
  }
  for (uint32_t i = 0; i < parts; ++i)
    for (void *p : {(void *)w[i], (void *)half[i], (void *)full[i], (void *)wide[i]}) rt.free(p);
  for (void *p : qkv) rt.free(p);
  for (void *p : {(void *)x, (void *)count, (void *)projected}) rt.free(p);
}

// Both decode paths carry independent state across tokens, as does the scalar reference.
static void check_gdp(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  using Gdp = nano_ref::Gdp;
  constexpr uint32_t heads = Gdp::heads, key = Gdp::key, value = Gdp::value, updates = Gdp::updates;
  constexpr uint32_t q = Gdp::q, v = Gdp::v, c = Gdp::c;
  auto *qw = noise(rt, 4 * q, 21), *kw = noise(rt, 4 * updates * q, 22), *vw = noise(rt, 4 * updates * v, 23);
  auto *log_a = noise(rt, heads, 24), *dt = noise(rt, heads, 25), *norm = noise(rt, v, 26);
  auto *gb = host<float>(rt, heads * (1 + updates)), *raw = host<float>(rt, v);
  auto *a = host<float>(rt, heads), *b = host<float>(rt, heads * updates), *z = host<float>(rt, v);
  ggml_bf16_t *history[2], *out[2];
  float *u[2], *state[2];
  for (int i = 0; i < 2; ++i) {
    history[i] = noise(rt, 3 * c, 27);
    out[i] = host<ggml_bf16_t>(rt, v);
    u[i] = host<float>(rt, c);
    state[i] = host<float>(rt, v * key);
  }
  Gdp ref(history[0]);
  std::vector<ggml_bf16_t> taps(qw, qw + 4 * q);
  taps.insert(taps.end(), kw, kw + 4 * updates * q);
  taps.insert(taps.end(), vw, vw + 4 * updates * v);
  const void *none = nullptr;
  const uint64_t stride = 0;
  auto kernel = [&](const char *name) { return lib.get(0, "gdn_bf16", name); };
  std::mt19937 rng(28);
  auto fill = [&](float *p, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) p[i] = float(rng() % 4096) / 2048.f - 1.f;
  };
  for (uint32_t step = 0; step < 4; ++step) {
    auto *x = noise(rt, c, 30 + step);
    fill(a, heads);
    fill(b, heads * updates);
    fill(z, v);
    ref.convolve(x, taps.data());
    ref.decode(a, b, log_a, dt, z, norm);
    list.launch(kernel("gdn_conv_save_bf16"), {x, qw, kw, vw, history[0], u[0], q, none, stride, none}, c / key, 1, 1,
                key);
    list.launch(kernel("gdn_decode_fused"),
                {u[0], a, b, log_a, dt, state[0], z, norm, out[0], none, stride, none}, heads, 1, 1, value * 4);
    list.launch(kernel("gdn_conv_bf16"), {x, qw, kw, vw, history[1], u[1], q, none, stride}, c / key, 1, 1, key);
    list.launch(kernel("gdn_save_bf16"), {x, 1u, history[1], none, stride, none}, c / 128, 1, 1, 128);
    list.launch(kernel("gdn_gates_bf16"), {a, b, log_a, dt, gb, heads}, 1, 1, 1, 32);
    list.launch(kernel("gdn_decode"), {u[1], gb, state[1], raw, none, stride, none}, heads, 1, 1, value * 4);
    list.launch(kernel("gdn_gated_bf16"), {raw, z, norm, out[1]}, heads, 1, 1, value);
    list.synchronize();
    for (int i = 0; i < 2; ++i) {
      EXPECT(!std::memcmp(history[i], ref.history.data(), 3 * c * sizeof(*history[i])),
             "GDP history mismatch at step %u, path %d", step, i);
      check_fp32(i ? "convolution" : "fused convolution", u[i], ref.u);
      check_fp32(i ? "state" : "fused state", state[i], ref.state);
      near(i ? "GDP output" : "fused GDP output", v, out[i], ref.out);
    }
    for (uint32_t i = 0; i < c; ++i) near("convolution parity", i, u[0][i], u[1][i], 1e-5);
    for (uint32_t i = 0; i < v * key; ++i) near("state parity", i, state[0][i], state[1][i], 1e-5);
    near("GDP output parity", v, out[0], out[1]);
    rt.free(x);
  }
  for (int i = 0; i < 2; ++i)
    for (void *p : {(void *)history[i], (void *)out[i], (void *)u[i], (void *)state[i]}) rt.free(p);
  for (void *p : {(void *)qw, (void *)kw, (void *)vw, (void *)log_a, (void *)dt, (void *)norm, (void *)gb, (void *)raw,
                  (void *)a, (void *)b, (void *)z})
    rt.free(p);
}

// Five live rows launch six groups. Give the spare group a distinct slot so a stray write is deterministic.
static void check_gdp_padding(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  using Gdp = nano_ref::Gdp;
  constexpr uint32_t rows = 5, heads = Gdp::heads, key = Gdp::key, q = Gdp::q, value = Gdp::v, c = Gdp::c;
  const uint32_t grid = step_width(rows);
  auto *plan = host<StepPlan>(rt, 1);
  plan->nrows = rows;
  for (uint32_t t = 0; t < grid; ++t) plan->rows[t].slot = t;
  auto *x = noise(rt, grid * c, 51), *taps = noise(rt, 4 * c, 52);
  auto *history = host<ggml_bf16_t>(rt, grid * 3 * c), *saved = host<ggml_bf16_t>(rt, grid * 3 * c);
  auto *u = host<float>(rt, grid * c), *state = host<float>(rt, grid * value * key);
  auto *snapshot = host<float>(rt, grid * value * key);
  auto *gates = host<float>(rt, grid * value);
  auto *norm = noise(rt, value, 53), *out = host<ggml_bf16_t>(rt, grid * value);
  std::fill_n(gates, grid * value, .5f);
  for (uint32_t window : {0u, 1u}) {
    plan->window = window;
    std::fill_n(u, grid * c, -99.f);
    std::fill_n(out, grid * value, ggml_fp32_to_bf16(-99.f));
    list.launch(lib.get(0, "gdn_bf16", "gdn_conv_save_bf16"),
                {x, taps, taps + 4 * q, taps + 16 * q, history, u, q, plan, 3 * c * sizeof(*history),
                 window ? saved : nullptr},
                c / key, grid, 1, key);
    list.launch(lib.get(0, "gdn_bf16", "gdn_decode_fused"),
                {u, gates, gates, norm, norm, state, gates, norm, out, plan, value * key * sizeof(*state),
                 window ? snapshot : nullptr},
                heads, grid, 1, Gdp::value * 4);
    list.synchronize();
    for (uint32_t i = 0; i < grid * c; ++i)
      EXPECT((u[i] == -99.f) == (i >= rows * c), "window %u: wrong convolution write at %u", window, i);
    for (uint32_t i = 0; i < grid * value; ++i)
      EXPECT((ggml_bf16_to_fp32(out[i]) == -99.f) == (i >= rows * value),
             "window %u: wrong GDP write at %u", window, i);
    for (uint32_t i = rows * 3 * c; i < grid * 3 * c; ++i)
      EXPECT(!history[i].bits && !saved[i].bits, "window %u: padding wrote history[%u]", window, i);
    for (uint32_t i = rows * value * key; i < grid * value * key; ++i)
      EXPECT(!state[i] && !snapshot[i], "window %u: padding wrote state[%u]", window, i);
  }
  for (auto *p : {x, taps, history, saved, norm, out}) rt.free(p);
  for (auto *p : {u, state, snapshot, gates}) rt.free(p);
  rt.free(plan);
}

static void check_bytes(const char *what, const uint8_t *got, const std::vector<uint8_t> &want) {
  for (size_t i = 0; i < want.size(); ++i)
    EXPECT(got[i] == want[i], "%s byte %zu: %02x, expected %02x", what, i, unsigned(got[i]), unsigned(want[i]));
}

static float a8_scale(const uint8_t *row, uint32_t n, uint32_t i) {
  float scale;
  std::memcpy(&scale, row + n + i / 32 * sizeof(scale), sizeof(scale));
  return scale;
}

// Four blocks: one BF16 step below, at and above a power-of-two scale boundary, then all zeros.
static void scale_boundaries(ggml_bf16_t *w, ggml_bf16_t *x) {
  constexpr float midpoints[] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  for (int b = 0; b < 4; ++b) {
    for (int i = 0; i < 32; ++i) {
      const float sign = i % 2 ? -1.f : 1.f;
      const float weight = i ? sign * midpoints[i % std::size(midpoints)] : 6.f + (b - 1) / 32.f;
      const float input = i ? sign * (i + .5f) : 127.f + (b - 1) / 2.f;
      w[b * 32 + i] = ggml_fp32_to_bf16(b == 3 ? 0 : std::ldexp(weight, b - 3));
      x[b * 32 + i] = ggml_fp32_to_bf16(b == 3 ? 0 : std::ldexp(input, b - 8));
    }
  }
}

static void check_mxfp4(ze::Runtime &rt, ze::Library &lib, ze::List &list, bool boundaries) {
  constexpr uint32_t n = 64, k = 128, rows = 3, act = k + k / 8, hidden = n + n / 8;
  auto *w = noise(rt, n * k, 41), *x = noise(rt, rows * k, 42);
  if (boundaries) scale_boundaries(w, x);
  const auto weights = nano_ref::mxfp4(w, n * k), inputs = nano_ref::a8(x, rows, k);
  auto *packed = host<uint8_t>(rt, n * k / 2 + n * k / 32), *a8 = host<uint8_t>(rt, rows * act);
  std::fill_n(packed, weights.size(), 0xff);
  std::fill_n(a8, inputs.size(), 0xff);
  auto *y = host<float>(rt, rows * n);
  auto *h = host<uint8_t>(rt, rows * hidden);
  auto *groups = host<MoeGroup>(rt, rows);
  auto *count = host<uint32_t>(rt, 1);
  *count = rows;
  for (uint32_t r = 0; r < rows; ++r) groups[r] = {0, 1, {r}};
  const void *none = nullptr;
  const uint64_t slot_bytes = 0, offset = 0;
  const uint32_t local = 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, 1);
  list.launch(lib.get(0, "moe_mxfp4", "bf16_to_mxfp4"), {w, n * k / 32, packed, packed + n * k / 2}, n * k / 128, 1,
              1, 64);
  list.launch(lib.get(0, "moe_mxfp4", "moe_quantize_bf16_a8"), {x, k, rows, a8}, (rows * k / 32 + 3) / 4, 1, 1, 64);
  list.synchronize();
  check_bytes("MXFP4", packed, weights);
  check_bytes("A8", a8, inputs);
  list.launch(lib.get(0, "moe_mxfp4_g1", "mv_mxfp4_head"), {packed, n, k / 32, a8, k, act, rows, y}, n / MOE_WG_ROWS,
              1, 1, local);
  list.launch(lib.get(0, "moe_mxfp4_g1", "moe_w1_act_a8"),
              {packed, slot_bytes, groups, count, n, k / 32, offset, a8, k, act, 1u, h, none}, n / MOE_WG_ROWS, rows,
              1, local);
  list.synchronize();
  std::vector<double> weight(n * k), product(rows * n);
  for (uint32_t i = 0; i < n * k; ++i) {
    const uint32_t code = weights[i / 2] >> (i % 2 * 4) & 15;
    const double scale = std::ldexp(1., int(weights[n * k / 2 + i / 32]) - 127);
    weight[i] = (code & 8 ? -1 : 1) * nano_ref::e2m1[code & 7] * scale;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    const auto *input = &inputs[r * act];
    for (uint32_t c = 0; c < n; ++c)
      for (uint32_t i = 0; i < k; ++i)
        product[r * n + c] += weight[c * k + i] * int8_t(input[i]) * a8_scale(input, k, i);
  }
  check_fp32("MXFP4 product", y, product);
  // The fused product applies squared ReLU with a soft cap of 16, then packs a fresh A8 block.
  for (uint32_t r = 0; r < rows; ++r) {
    const auto *row = h + r * hidden;
    for (uint32_t c = 0; c < n; c += 32) {
      double activation[32];
      for (uint32_t j = 0; j < 32; ++j) {
        const double capped = 16 * std::tanh(std::max(product[r * n + c + j], 0.) / 16);
        activation[j] = capped * capped;
      }
      const double scale = *std::max_element(activation, activation + 32) / 127;
      near("activation scale", (r * n + c) / 32, a8_scale(row, n, c), scale, 1e-5 * scale);
      for (uint32_t j = 0; j < 32; ++j) {
        const int code = scale ? int(std::round(activation[j] / scale)) : 0;
        EXPECT(row[c + j] == code, "activation[%u,%u]: %d, expected %d", r, c + j, int8_t(row[c + j]), code);
      }
    }
  }
  for (void *p : {(void *)w, (void *)x, (void *)packed, (void *)a8, (void *)y, (void *)h, (void *)groups,
                  (void *)count})
    rt.free(p);
}

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  if (!lib.has_module(0, "attention_bf16") || !lib.has_module(0, "gdp_chunk"))
    return test::skip("Nano attention and chunked GDP modules unavailable for this card");
  ze::List list(rt, 0, ze::List::immediate);
  for (uint32_t heads : {8u, 16u}) {
    check_attention(rt, lib, list, heads, false);
    check_attention(rt, lib, list, heads, true);
    check_fp8_prompt(rt, lib, list, heads);
  }
  check_fp8_index(rt, lib, list);
  check_pack(rt, lib, list);
  check_connection(rt, lib, list);
  check_mxfp8(rt, lib, list);
  check_projections(rt, lib, list, 16, 32);
  check_projections(rt, lib, list, 24, 72);
  check_gdp(rt, lib, list);
  check_gdp_padding(rt, lib, list);
  check_mxfp4(rt, lib, list, false);
  check_mxfp4(rt, lib, list, true);
}
