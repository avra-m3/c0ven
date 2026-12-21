// Nano prompt and decode kernels against scalar references with synthetic inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>

#include "step.h"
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
  auto *decode = host<ggml_bf16_t>(rt, size), *prefill = host<ggml_bf16_t>(rt, size);
  auto *part = host<float>(rt, rows * heads * (budget / 64) * (width + 2));
  step->nrows = prompt->n = rows;
  for (uint32_t p = 0; p < pages; ++p) pt[p] = pages - 1 - p;
  for (uint32_t i = 0; i < budget; ++i) {
    const auto cell = kv_cell(pt[i / KV_PAGE_CELLS], i);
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
  list.launch(kernel("attn_transpose"), {q, qt}, heads, rows, 1, width);
  list.launch(kernel("p_attn_xmx"), {qt, pt, k, v, heads, heads, 1u, cells, counts, prompt, prefill, pages, budget},
              1, 1, 1, width);
  list.launch(kernel(heads == 8 ? "attn_split8" : "attn_split"),
              {q, k, v, pt, pages, heads, 1u, cells, counts, step, part}, 1, rows, budget / 64, width);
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

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  if (rt.cards()[0].is_hpg()) return test::skip("Nano attention and chunked GDP require Xe2");
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  for (uint32_t heads : {8u, 16u}) check_attention(rt, lib, list, heads);
  check_pack(rt, lib, list);
}
