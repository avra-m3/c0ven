// Nano prompt and decode kernels against scalar references with synthetic inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>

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
  check_pack(rt, lib, list);
}
