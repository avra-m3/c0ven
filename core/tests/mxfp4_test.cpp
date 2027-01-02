// Nano MXFP4 prompt activation and scatter against scalar products, including scales outside FP16.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "ggml.h"
#include "moe_tile.h"
#include "test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace {

constexpr float kE2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

float scale_f32(uint8_t e) {
  uint32_t u = (e == 255) ? 0x7fc00000u : (uint32_t(e) << 23);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

int main() try {
  if (test::gpus() == 0) return test::no_gpu();
  constexpr uint32_t N = 128, K = 128, T = 41;
  constexpr uint64_t code_bytes = uint64_t(N) * K / 2;
  constexpr uint64_t scale_bytes = uint64_t(N) * (K / 32);
  constexpr uint64_t slot_bytes = code_bytes + scale_bytes;

  std::vector<uint8_t> slot(slot_bytes);
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t u = 0; u < K / 32; ++u) {
      const uint32_t b = r * (K / 32) + u;
      for (uint32_t i = 0; i < 16; ++i) {
        uint8_t lo = uint8_t((r + u + i) & 15u);
        uint8_t hi = uint8_t((r * 3 + u + i + 5) & 15u);
        slot[16 * b + i] = uint8_t(lo | (hi << 4));
      }
      // One DPAS must handle adjacent columns on opposite sides of the FP16 scale range.
      const uint8_t scale = uint8_t(125u + (r + u) % 5u);
      slot[code_bytes + b] = (r < 16 && r % 2 == 0) ? (r % 4 == 0 ? 100u : 141u) : scale;
    }
  }
  std::vector<ggml_fp16_t> xh(T * K);
  std::vector<float> xf(T * K);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t k = 0; k < K; ++k) {
      float v = 0.25f * float(int((t * 7 + k * 3) % 17) - 8);
      // The last row gives a normal FP16 activation even in columns with exponent 100.
      if (t == T - 1) v = k % 32 < 16 ? 32768.f : -32768.f;
      xh[t * K + k] = ggml_fp32_to_fp16(v);
      xf[t * K + k] = ggml_fp16_to_fp32(xh[t * K + k]);
    }
  }

  // With only small scales, underflow cannot hide behind the contributions of larger scales.
  std::vector<uint8_t> tiny_slot = slot;
  std::fill(tiny_slot.begin() + code_bytes, tiny_slot.end(), uint8_t(100));

  auto reference = [&](const std::vector<uint8_t> &weights) {
    std::vector<double> ref(T * N);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (uint32_t u = 0; u < K / 32; ++u) {
          const uint32_t b = r * (K / 32) + u;
          const double sc = scale_f32(weights[code_bytes + b]);
          for (uint32_t i = 0; i < 16; ++i) {
            uint8_t byte = weights[16 * b + i];
            acc += double(xf[t * K + 32 * u + 2 * i]) * (double(kE2M1[byte & 15u]) * sc);
            acc += double(xf[t * K + 32 * u + 2 * i + 1]) * (double(kE2M1[byte >> 4]) * sc);
          }
        }
        ref[t * N + r] = acc;
      }
    return ref;
  };

  engine::ze::Runtime rt;
  engine::ze::Library lib(rt);
  engine::ze::List L(rt, 0, engine::ze::List::immediate);

  auto *d_cache = static_cast<uint8_t *>(rt.alloc_device(0, 2 * slot_bytes));
  auto *d_x = static_cast<uint16_t *>(rt.alloc_device(0, xh.size() * 2));
  auto *d_h = static_cast<ggml_fp16_t *>(rt.alloc_host(T * N * sizeof(ggml_fp16_t)));
  auto *d_y = static_cast<float *>(rt.alloc_host(T * N * 4));
  auto *d_asg = static_cast<uint32_t *>(rt.alloc_host(T * 4));
  auto *d_tiles = static_cast<MoeTile *>(rt.alloc_host(sizeof(MoeTile)));
  auto *d_ntiles = static_cast<uint32_t *>(rt.alloc_host(4));
  L.copy(d_cache, slot.data(), slot_bytes);
  L.copy(d_cache + slot_bytes, tiny_slot.data(), slot_bytes);
  L.copy(d_x, xh.data(), xh.size() * 2);
  for (uint32_t t = 0; t < T; ++t) d_asg[t] = t;
  *d_ntiles = 1;

  auto check_case = [&](uint32_t slot_id, const std::vector<double> &expected, const char *label) {
    *d_tiles = MoeTile{0, slot_id, 0, T};
    std::fill_n(d_h, T * N, 0xffff);
    L.launch(lib.get(0, "moe_mxfp4", "moe_mxfp4_w1_act"),
             {d_cache, slot_bytes, uint64_t(0), d_tiles, d_ntiles, N, K, d_x, d_h},
             N / 128, 1, 1, 128);
    std::fill(d_y, d_y + T * N, NAN);
    L.launch(lib.get(0, "moe_mxfp4", "moe_mxfp4_w2_scatter"),
             {d_cache, slot_bytes, uint64_t(0), d_tiles, d_ntiles, N, K, d_x, d_asg, d_y},
             N / 128, 1, 1, 128);
    L.synchronize();
    int max_ulp = 0;
    double maxerr = 0.0, maxref = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const double z = 16 * std::tanh(std::max(0.0, expected[i]) / 16);
      const auto want = ggml_fp32_to_fp16(float(z * z));
      // Nonnegative FP16 codes are ordered. Allow the device tanh to move the final rounding by one step.
      const int ulp = std::abs(int(d_h[i]) - int(want));
      EXPECT(ulp <= (want ? 1 : 0), "mxfp4_test %s W1: [%zu] %04x vs %04x", label, i, unsigned(d_h[i]),
             unsigned(want));
      max_ulp = std::max(max_ulp, ulp);
      const double err = std::fabs(double(d_y[i]) - expected[i]);
      EXPECT(std::isfinite(err), "mxfp4_test %s: non-finite error at %zu", label, i);
      EXPECT(err <= 1e-3 * std::fabs(expected[i]), "mxfp4_test %s: [%zu] %.7g vs %.7g",
             label, i, double(d_y[i]), expected[i]);
      maxref = std::max(maxref, std::fabs(expected[i]));
      maxerr = std::max(maxerr, err);
    }
    if (!(maxref > 0.0) || maxerr / maxref > 1e-3) {
      std::fprintf(stderr, "mxfp4_test %s FAIL: maxerr=%.3e maxref=%.3e rel=%.3e\n",
                   label, maxerr, maxref, maxerr / maxref);
      throw std::runtime_error("mxfp4_test mismatch");
    }
    std::printf("mxfp4_test %s: W1 %d ULP, W2 rel=%.2e PASS\n", label, max_ulp, maxerr / maxref);
  };

  check_case(0, reference(slot), "mixed-scales");
  check_case(1, reference(tiny_slot), "small-scale-e100");

  rt.free(d_cache);
  rt.free(d_x);
  rt.free(d_h);
  rt.free(d_y);
  rt.free(d_asg);
  rt.free(d_tiles);
  rt.free(d_ntiles);
  std::printf("PASS\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "mxfp4_test: %s\n", e.what());
  return 1;
}
