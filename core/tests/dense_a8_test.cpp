// Xe2 Q8_0 prompt GEMM against signed integer dots scaled once per 32 inputs. The output padding
// must stay untouched, including token tiles past the live row count of a replayed prompt list.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "load/runs.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  if (rt.cards()[0].ip() != "20.1.0") return test::skip("requires bmg-g21");
  ze::Library lib(rt);
  ze::List L(rt, 0, ze::List::immediate);
  auto quantize = lib.get(0, "common", "quantize_f16_a8");
  auto kernel = lib.get(0, "qgemm_q8_0", "dense_a8");
  std::mt19937 rng(457);
  const uint32_t tokens = 67;
  auto *nt = static_cast<uint32_t *>(rt.alloc_host(sizeof(uint32_t)));
  struct Shape {
    uint32_t rows, K, ldy;
  };
  // Odd output stride and short tiles, then the Qwen4 shared gate/up projection split over two cards.
  for (auto [rows, K, ldy] : {Shape{69, 96, 73}, Shape{69, 640, 73}, Shape{256, 2048, 256}}) {
    const size_t size = (size_t)tokens * ldy;
    auto *y = static_cast<float *>(rt.alloc_host(size * sizeof(float)));
    auto *yh = static_cast<uint16_t *>(rt.alloc_host(size * sizeof(uint16_t)));
    const uint32_t units = K / 32, pitch = K + 4 * units;
    auto file = test::random_blocks(QT_Q8_0, rows * units, rng);
    std::vector<uint8_t> runs(runs_bytes(QT_Q8_0, rows * units));
    to_runs(QT_Q8_0, {{file.data(), (uint64_t)units * 34, 0, rows, 0, units}}, runs.data());
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(0, runs.size()));
    L.copy(dW, runs.data(), runs.size());

    const uint32_t ldx = K + 5;
    std::vector<uint16_t> input((size_t)tokens * ldx, 0x7e00);
    std::vector<uint8_t> x((size_t)tokens * pitch);
    for (uint32_t t = 0; t < tokens; t++)
      for (uint32_t u = 0; u < units; u++) {
        uint16_t *v = input.data() + (size_t)t * ldx + 32 * u;
        const float amp = (t + u) % 11 == 0 ? 0 : (float)(1 + (t + u) % 9) / 64;
        float amax = 0;
        for (uint32_t j = 0; j < 32; j++) {
          const float q = j == 0 ? -127.0f : j == 1 ? -0.5f : j == 2 ? 0.5f : ((int)(rng() % 509) - 254) * 0.5f;
          v[j] = ggml_fp32_to_fp16(amp * q);
          amax = std::max(amax, std::abs(ggml_fp16_to_fp32(v[j])));
        }
        const float d = amax / 127, id = d == 0 ? 0 : 1 / d;
        uint8_t *row = x.data() + (size_t)t * pitch;
        for (uint32_t j = 0; j < 32; j++) row[32 * u + j] = (int8_t)std::round(ggml_fp16_to_fp32(v[j]) * id);
        std::memcpy(row + K + 4 * u, &d, 4);
      }
    auto *dInput = static_cast<uint16_t *>(rt.alloc_device(0, input.size() * 2));
    auto *dX = static_cast<uint8_t *>(rt.alloc_device(0, x.size()));
    L.copy(dInput, input.data(), input.size() * 2);
    L.synchronize();
    std::vector<float> ref(size);
    for (uint32_t t = 0; t < tokens; t++)
      for (uint32_t r = 0; r < rows; r++) {
        float sum = 0;
        const uint8_t *a = x.data() + (size_t)t * pitch;
        for (uint32_t u = 0; u < units; u++) {
          const uint8_t *b = file.data() + ((size_t)r * units + u) * 34;
          int dot = 0;
          for (uint32_t j = 0; j < 32; j++) dot += (int8_t)a[32 * u + j] * (int8_t)b[2 + j];
          float dx;
          uint16_t dh;
          std::memcpy(&dx, a + K + 4 * u, 4);
          std::memcpy(&dh, b, 2);
          sum = std::fma((float)dot, ggml_fp16_to_fp32(dh) * dx, sum);
        }
        ref[t * ldy + r] = sum;
      }
    for (uint32_t live : {0u, 1u, 37u, tokens}) {
      *nt = live;
      std::vector<uint8_t> back(x.size(), 0xcd);
      L.copy(dX, back.data(), back.size());
      L.launch(quantize, {dInput, K, ldx, nt, dX}, (units + 3) / 4, tokens, 1, 64);
      L.copy(back.data(), dX, back.size());
      L.synchronize();
      for (size_t j = 0; j < back.size(); j++)
        EXPECT(back[j] == (j < (size_t)live * pitch ? x[j] : 0xcd), "a8 K %u live %u byte %zu", K, live, j);
      for (uint32_t half : {0u, 1u}) {
        std::fill_n(y, size, INFINITY);
        std::fill_n(yh, size, 0x7c00);
        void *out = half ? (void *)yh : (void *)y;
        L.launch(kernel, {dW, rows, K, dX, nt, out, ldy, half}, (rows + 63) / 64, (tokens + 31) / 32, 1, 64);
        L.synchronize();
        for (uint32_t t = 0; t < tokens; t++)
          for (uint32_t r = 0; r < ldy; r++) {
            size_t dst = (size_t)t * ldy + r;
            float want = t < live && r < rows ? ref[dst] : INFINITY;
            uint16_t h = ggml_fp32_to_fp16(want);
            EXPECT(half ? yh[dst] == h : y[dst] == want,
                   "K %u live %u t %u col %u half %u: got %g, want %g", K, live, t, r, half,
                   half ? ggml_fp16_to_fp32(yh[dst]) : y[dst], want);
          }
      }
    }
    rt.free(dInput);
    rt.free(dX);
    rt.free(dW);
    rt.free(y);
    rt.free(yh);
  }
  rt.free(nt);
  std::printf("PASS\n");
}
