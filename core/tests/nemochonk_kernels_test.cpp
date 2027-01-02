// Nano prompt and decode kernels against scalar references with synthetic inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "models/shared/kernel_layout.h"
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

static void check_attention(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t heads) {
  constexpr uint32_t width = 256, budget = 2048, pages = budget / KV_PAGE_CELLS;
  // Nine rows leave the final Xe2 group partial with either head count.
  constexpr uint32_t lengths[] = {1, 63, 64, 65, 67, 128, 129, 2047, 2048};
  constexpr uint32_t rows = std::size(lengths);
  const uint32_t size = rows * heads * width;
  auto *step = host<StepPlan>(rt, 1);
  auto *prompt = host<PromptPlan>(rt, 1);
  auto *pt = host<uint32_t>(rt, pages);
  auto *cells = host<uint32_t>(rt, rows * budget);
  auto *counts = host<uint32_t>(rt, rows);
  auto *q = host<ggml_bf16_t>(rt, size), *qt = host<ggml_bf16_t>(rt, size);
  auto *k = host<ggml_bf16_t>(rt, budget * width), *v = host<ggml_bf16_t>(rt, budget * width);
  auto *decode = host<ggml_bf16_t>(rt, size), *prefill = host<ggml_bf16_t>(rt, size);
  auto *part = host<float>(rt, rows * heads * (budget / 64) * (width + 2));
  step->nrows = prompt->n = rows;
  for (uint32_t p = 0; p < pages; ++p) pt[p] = pages - 1 - p;
  for (uint32_t i = 0; i < budget; ++i) {
    const auto cell = kv_cell(pt[i / KV_PAGE_CELLS], i);
    k[cell * width] = k[cell * width + width - 1] = ggml_fp32_to_bf16(i == 64 ? 1.f : 0.f);
    for (uint32_t d = 0; d < width; ++d)
      v[cell * width + d] = ggml_fp32_to_bf16((i < 64 ? 1.f : -1.f) * (d % 3 ? -1.f : 1.f));
  }
  for (uint32_t r = 0; r < rows; ++r) {
    counts[r] = lengths[r];
    step->rows[r].pos = counts[r] - 1;
    for (uint32_t i = 0; i < counts[r]; ++i) cells[r * budget + i] = i;
    // The first and last channels cancel except on a different head in each four-head tile.
    for (uint32_t h = 0; h < heads; ++h) {
      const uint32_t at = (r * heads + h) * width;
      q[at] = ggml_fp32_to_bf16(16.f);
      q[at + width - 1] = ggml_fp32_to_bf16(h % 4 == h / 4 ? 16.f : -16.f);
    }
  }
  auto kernel = [&](const char *name) { return lib.get(0, "attention_bf16", name); };
  list.launch(kernel("attn_transpose"), {q, qt}, heads, rows, 1, width);
  const auto grid = kernel_layout::select_nano_prompt(lib.arch(0), heads, rows);
  const auto attn = kernel("p_attn_xmx");
  if (lib.arch(0).is_hpg()) {
    ze_kernel_properties_t props = {ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    ZE_CHECK(zeKernelGetProperties(attn, &props));
    EXPECT(props.localMemSize <= 32768 && props.spillMemSize == 0, "Xe-HPG prompt: SLM %u, spills %u",
           props.localMemSize, props.spillMemSize);
  }
  list.launch(attn, {qt, pt, k, v, heads, heads, 1u, cells, counts, prompt, prefill, pages, budget, nullptr, nullptr, budget},
              1, grid.groups, 1, grid.local_x);
  list.launch(kernel(heads == 8 ? "attn_split8" : "attn_split"),
              {q, k, v, pt, pages, heads, 1u, cells, counts, step, part, nullptr, nullptr, budget}, 1, rows, budget / 64, width);
  list.launch(kernel(heads == 8 ? "attn_merge8" : "attn_merge"), {heads, counts, step, part, decode},
              heads, rows, 1, width);
  list.synchronize();
  auto bf = [](float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); };
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t h = 0; h < heads; ++h) {
      const double peak = h % 4 == h / 4 ? std::exp(2.) : 1.;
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

// The peak tests tanh contraction. The other product rounds to 3.5f before the half-unit bias.
static void check_full_w1(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t n = MOE_WG_ROWS, k = 64, stride = k + k / 8, hidden = n + n / 8, ranks = 4;
  constexpr float dots[] = {0x1.8d52a8p-2f, 0x1.2d44a6p+1f};
  const float capped = float(16 * std::tanh(double(dots[1]) / 16));
  const float scale = capped * capped / 127;
  auto *w = host<uint8_t>(rt, n * k / 2 + n * k / 32), *x = host<uint8_t>(rt, stride);
  w[0] = w[k / 2 + 16] = 2;  // Each row selects one block's first value with weight +1.
  std::fill_n(w + n * k / 2, n * k / 32, 127);
  x[0] = x[32] = 1;
  x[1] = x[33] = 127;
  std::memcpy(x + k, dots, sizeof(dots));
  auto *group = host<MoeGroup>(rt, 1);
  auto *count = host<uint32_t>(rt, 1);
  *count = 1;
  auto *h = host<uint8_t>(rt, ranks * hidden);
  std::vector<uint8_t> want(ranks * hidden, 0xff);
  const void *none = nullptr;
  for (uint32_t g = 1; g <= ranks; ++g) {
    *group = {0, g, {0, 1, 2, 3}};
    std::fill_n(h, ranks * hidden, 0xff);
    list.launch(lib.get(0, "moe_mxfp4_w1_g" + std::to_string(g), "moe_w1_act_a8"),
                {w, uint64_t(0), group, count, n, k / 32, uint64_t(0), x, k, stride, ranks, h, none},
                1, 1, 1, 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, g));
    list.synchronize();
    auto *row = want.data() + (g - 1) * hidden;
    std::fill_n(row, hidden, 0);
    row[0] = 4;
    row[1] = 127;
    std::memcpy(row + n, &scale, sizeof(scale));
    check_bytes("full W1", h, want);
  }
  for (void *p : {(void *)w, (void *)x, (void *)group, (void *)count, (void *)h}) rt.free(p);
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

static void check_routes(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t rows = 3, experts = 512, used = 10, width = 768, jobs = rows * used;
  constexpr float scale = 2.5f;
  auto *logits = host<float>(rt, rows * experts), *bias = host<float>(rt, experts);
  auto *ids = host<int32_t>(rt, jobs);
  auto *weights = host<float>(rt, jobs);
  std::fill_n(bias, experts, 0.f);
  bias[experts - 1] = .375f;
  for (uint32_t e = 0; e < experts; ++e) {
    logits[e] = e < used ? 1.f : 0.f;
    logits[experts + e] = -2.f;
    logits[2 * experts + e] = float(e % 32) / 16;
  }
  list.launch(lib.get(0, "router_bf16", "route_sigmoid"), {logits, bias, scale, ids, weights}, rows, 1, 1, 16);
  list.synchronize();
  for (uint32_t r = 0; r < rows; ++r) {
    auto p = [&](uint32_t e) { return 1. / (1. + std::exp(-double(logits[r * experts + e]))); };
    std::vector<uint32_t> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return p(a) + bias[a] > p(b) + bias[b]; });
    double total = 0;
    for (uint32_t k = 0; k < used; ++k) total += p(order[k]);
    for (uint32_t k = 0; k < used; ++k) {
      const uint32_t j = r * used + k;
      EXPECT(ids[j] == int32_t(order[k]), "biased membership at rank %u", j);
      near("unbiased route", j, weights[j], scale * p(order[k]) / total, 1e-5);
    }
  }
  EXPECT(ids[0] == 511 && weights[0] < weights[1], "bias must promote a less probable expert");

  auto *products = host<float>(rt, jobs * width), *second = host<float>(rt, jobs * width);
  auto *cpu = host<float>(rt, jobs * width);
  auto *mask = host<uint8_t>(rt, jobs);
  auto *sum = host<ggml_bf16_t>(rt, rows * width), *norm = host<ggml_bf16_t>(rt, rows * width);
  auto *gamma = host<ggml_bf16_t>(rt, width);
  for (uint32_t i = 0; i < width; ++i) gamma[i] = ggml_fp32_to_bf16(1.f + (i % 3) * .25f);
  for (uint32_t j = 0; j < jobs; ++j) {
    const auto k = j % used;
    mask[j] = j / used == 2 || (j / used == 1 && k % 2);
    weights[j] = float(k + 1) / 64;
    for (uint32_t i = 0; i < width; ++i) {
      const auto t = j * width + i;
      products[t] = float(int((i + j) % 11) - 5);
      second[t] = float(i % 5) * .5f;
      cpu[t] = float(3 * k + i % 7);
    }
  }
  // In rank order the small second contribution disappears before cancellation at the third.
  for (uint32_t k = 0; k < used; ++k) products[k * width] = 0;
  products[0] = 0x1p30f;
  products[width] = 1;
  products[2 * width] = -0x1p29f;
  weights[2] = 2.f / 64;
  for (auto *peer : {static_cast<float *>(nullptr), second}) {
    list.launch(lib.get(0, "router_bf16", "route_sum"), {products, peer, cpu, mask, weights, sum},
                width / 128, rows, 1, 128);
    list.barrier();
    list.launch(lib.get(0, "router_bf16", "latent_norm"), {sum, gamma, width, 1e-6f, norm}, rows, 1, 1, 256);
    list.synchronize();
    for (uint32_t r = 0; r < rows; ++r) {
      double ss = 0;
      for (uint32_t i = 0; i < width; ++i) {
        float v = 0;
        for (uint32_t j = r * used; j < (r + 1) * used; ++j) {
          const auto t = j * width + i;
          const float product = mask[j] ? cpu[t] : products[t] + (peer ? peer[t] : 0.f);
          v = std::fma(product, weights[j], v);
        }
        const auto b = ggml_fp32_to_bf16(v);
        EXPECT(sum[r * width + i].bits == b.bits, "rank sum at row %u column %u", r, i);
        ss += std::pow(double(ggml_bf16_to_fp32(b)), 2);
      }
      for (uint32_t i = 0; i < width; ++i) {
        const auto t = r * width + i;
        const double v = ggml_bf16_to_fp32(sum[t]) * ggml_bf16_to_fp32(gamma[i]) / std::sqrt(ss / width + 1e-6);
        check_bf16("latent norm", t, norm[t], ggml_fp32_to_bf16(float(v)));
      }
    }
  }
  for (void *p : {(void *)logits, (void *)bias, (void *)ids, (void *)weights, (void *)products, (void *)second,
                  (void *)cpu, (void *)mask, (void *)sum, (void *)norm, (void *)gamma})
    rt.free(p);
}

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  check_routes(rt, lib, list);
  for (uint32_t heads : {8u, 16u}) check_attention(rt, lib, list, heads);
  check_pack(rt, lib, list);
  check_connection(rt, lib, list);
  check_projections(rt, lib, list, 16, 32);
  check_projections(rt, lib, list, 24, 72);
  check_gdp(rt, lib, list);
  check_gdp_padding(rt, lib, list);
  check_mxfp4(rt, lib, list, false);
  check_mxfp4(rt, lib, list, true);
  check_full_w1(rt, lib, list);
}
