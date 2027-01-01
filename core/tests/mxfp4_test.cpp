// GPU + CPU unit test for MXFP4 expert kernels, including small E8M0 scales (e < 113) that would underflow FP16.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cpu/mxfp4.h"
#include "moe_tile.h"
#include "test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace {

constexpr float kE2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

uint16_t f32_to_f16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = u & 0x7fffffu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7c00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t u = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float scale_f32(uint8_t e) {
  uint32_t u = (e == 255) ? 0x7fc00000u : (uint32_t(e) << 23);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

int main() try {
  constexpr uint32_t N = 128, K = 128, T = 40;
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
      // Mix normal scales (e=125..129) with small scales (e=100, 2^-27) that would underflow FP16.
      slot[code_bytes + b] = (u == 0) ? 100u : uint8_t(125u + (r + u) % 5u);
    }
  }
  std::vector<uint16_t> xh(T * K);
  std::vector<float> xf(T * K);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t k = 0; k < K; ++k) {
      float v = 0.25f * float(int((t * 7 + k * 3) % 17) - 8);
      xh[t * K + k] = f32_to_f16(v);
      xf[t * K + k] = f16_to_f32(xh[t * K + k]);
    }
  }

  std::vector<double> ref(T * N, 0.0);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t r = 0; r < N; ++r) {
      double acc = 0.0;
      for (uint32_t u = 0; u < K / 32; ++u) {
        const uint32_t b = r * (K / 32) + u;
        const double sc = scale_f32(slot[code_bytes + b]);
        for (uint32_t i = 0; i < 16; ++i) {
          uint8_t byte = slot[16 * b + i];
          acc += double(xf[t * K + 32 * u + 2 * i]) * (double(kE2M1[byte & 15u]) * sc);
          acc += double(xf[t * K + 32 * u + 2 * i + 1]) * (double(kE2M1[byte >> 4]) * sc);
        }
      }
      ref[t * N + r] = acc;
    }
  }

  // Test small-scale-only matrix (all e=100) to guarantee non-zero exact output when FP16 would underflow to 0.
  std::vector<uint8_t> tiny_slot = slot;
  std::fill(tiny_slot.begin() + code_bytes, tiny_slot.end(), uint8_t(100));
  std::vector<double> tiny_ref(T * N, 0.0);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t r = 0; r < N; ++r) {
      double acc = 0.0;
      const double sc = scale_f32(100);
      for (uint32_t u = 0; u < K / 32; ++u) {
        const uint32_t b = r * (K / 32) + u;
        for (uint32_t i = 0; i < 16; ++i) {
          uint8_t byte = tiny_slot[16 * b + i];
          acc += double(xf[t * K + 32 * u + 2 * i]) * (double(kE2M1[byte & 15u]) * sc);
          acc += double(xf[t * K + 32 * u + 2 * i + 1]) * (double(kE2M1[byte >> 4]) * sc);
        }
      }
      tiny_ref[t * N + r] = acc;
    }

  if (test::gpus() == 0) return test::no_gpu();
  engine::ze::Runtime rt;
  engine::ze::Library lib(rt);
  engine::ze::List L(rt, 0, engine::ze::List::immediate);

  auto *d_cache = static_cast<uint8_t *>(rt.alloc_device(0, 2 * slot_bytes));
  auto *d_x = static_cast<uint16_t *>(rt.alloc_device(0, xh.size() * 2));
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
    std::fill(d_y, d_y + T * N, NAN);
    L.launch(lib.get(0, "moe_mxfp4", "moe_mxfp4_w2_scatter"),
             {d_cache, slot_bytes, uint64_t(0), d_tiles, d_ntiles, N, K, d_x, d_asg, d_y},
             N / 128, 1, 1, 128);
    L.synchronize();
    double maxerr = 0.0, maxref = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const double err = std::fabs(double(d_y[i]) - expected[i]);
      EXPECT(std::isfinite(err), "mxfp4_test %s: non-finite error at %zu", label, i);
      maxref = std::max(maxref, std::fabs(expected[i]));
      maxerr = std::max(maxerr, err);
    }
    if (!(maxref > 0.0) || maxerr / maxref > 1e-3) {
      std::fprintf(stderr, "mxfp4_test %s FAIL: maxerr=%.3e maxref=%.3e rel=%.3e\n",
                   label, maxerr, maxref, maxerr / maxref);
      throw std::runtime_error("mxfp4_test mismatch");
    }
    std::printf("mxfp4_test %s: rel=%.2e PASS\n", label, maxerr / maxref);
  };

  check_case(0, ref, "mixed-scales");
  check_case(1, tiny_ref, "small-scale-e100");

  rt.free(d_cache);
  rt.free(d_x);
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
