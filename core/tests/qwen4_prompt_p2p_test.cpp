// Split-aware Qwen4 prompt P2P kernels in kernels/models/qwen4/prompt.cl: p_moe_combine row bounds and mirrors,
// p_hc_mix coalesced loads and single-format x16 peer mirror, and local p_f16_to_bf16 conversion.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t kExperts = 256;
constexpr uint16_t kSentinel = 0xa5a5;

uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64);
  return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List list(rt, card, ze::List::immediate);

  std::mt19937 rng(2026);
  std::normal_distribution<float> normal(0.0f, 0.5f);

  constexpr uint32_t T = 6;
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  std::memset(pp, 0, sizeof(PromptPlan));

  // 1. p_moe_combine: full rows, split [r0, r1) vs [y2_r0, y2_r1), partial pp->n < T, and null out2.
  {
    const uint32_t yg_rows = T * Q_USED;
    auto *d_y = static_cast<uint16_t *>(rt.alloc_host((size_t)yg_rows * Q_EMBD * sizeof(uint16_t)));
    auto *d_inv = static_cast<uint32_t *>(rt.alloc_host((size_t)T * Q_USED * sizeof(uint32_t)));
    auto *d_w = static_cast<float *>(rt.alloc_host((size_t)T * Q_USED * sizeof(float)));
    auto *d_s = static_cast<float *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(float)));
    auto *d_rl = static_cast<float *>(rt.alloc_host((size_t)T * (kExperts + 1) * sizeof(float)));
    auto *d_out = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(uint16_t)));
    auto *d_out2 = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(uint16_t)));

    for (size_t i = 0; i < (size_t)yg_rows * Q_EMBD; i++) d_y[i] = ggml_fp32_to_fp16(normal(rng));
    for (uint32_t t = 0; t < T; t++) {
      for (uint32_t k = 0; k < Q_USED; k++) {
        d_inv[t * Q_USED + k] = (t * 5u + k * 7u) % yg_rows;
        d_w[t * Q_USED + k] = normal(rng) * 0.25f;
      }
      for (uint32_t c = 0; c <= kExperts; c++) d_rl[t * (kExperts + 1) + c] = normal(rng);
      for (uint32_t i = 0; i < Q_EMBD; i++) d_s[(size_t)t * Q_EMBD + i] = normal(rng);
    }

    auto ref_val = [&](uint32_t t, uint32_t i) -> float {
      float acc = 0.0f;
      for (uint32_t k = 0; k < Q_USED; k++)
        acc += d_w[t * Q_USED + k] * ggml_fp16_to_fp32(d_y[(size_t)d_inv[t * Q_USED + k] * Q_EMBD + i]);
      acc += host_sigmoid(d_rl[(size_t)t * (kExperts + 1) + kExperts]) * d_s[(size_t)t * Q_EMBD + i];
      return ggml_fp16_to_fp32(ggml_fp32_to_fp16(acc));
    };

    struct Case {
      uint32_t n, r0, r1, y2_r0, y2_r1;
      bool use_out2;
    };
    const Case cases[] = {
        {5, 0, T, 0, T, true},
        {5, 1, 3, 3, T, true},
        {4, 0, T, 0, 0, false},
    };
    for (const Case &cs : cases) {
      pp->n = cs.n;
      std::fill_n(d_out, (size_t)T * Q_EMBD, kSentinel);
      std::fill_n(d_out2, (size_t)T * Q_EMBD, kSentinel);
      uint16_t *p2 = cs.use_out2 ? d_out2 : nullptr;
      list.launch(lib.get(card, "qwen4_35b_prompt", "p_moe_combine"),
                  {d_y, d_inv, d_w, d_s, d_rl, pp, d_out, p2, cs.r0, cs.r1, cs.y2_r0, cs.y2_r1}, Q_EMBD / 512, T, 1,
                  64);
      list.synchronize();
      for (uint32_t t = 0; t < T; t++) {
        const bool want_out = t < cs.n && t >= cs.r0 && t < cs.r1;
        const bool want_out2 = cs.use_out2 && t < cs.n && t >= cs.y2_r0 && t < cs.y2_r1;
        for (uint32_t i = 0; i < Q_EMBD; i++) {
          const size_t idx = (size_t)t * Q_EMBD + i;
          if (want_out) {
            const float got = ggml_fp16_to_fp32(d_out[idx]);
            const float want = ref_val(t, i);
            EXPECT(std::fabs(got - want) <= 2e-3f, "p_moe_combine out mismatch at t=%u i=%u: %g vs %g", t, i, got,
                   want);
          } else {
            EXPECT(d_out[idx] == kSentinel, "p_moe_combine out overwritten outside [%u,%u) at t=%u i=%u", cs.r0,
                   std::min(cs.r1, cs.n), t, i);
          }
          if (want_out2) {
            const float got = ggml_fp16_to_fp32(d_out2[idx]);
            const float want = ref_val(t, i);
            EXPECT(std::fabs(got - want) <= 2e-3f, "p_moe_combine out2 mismatch at t=%u i=%u: %g vs %g", t, i, got,
                   want);
            if (want_out) EXPECT(d_out2[idx] == d_out[idx], "p_moe_combine mirror bits differ at t=%u i=%u", t, i);
          } else {
            EXPECT(d_out2[idx] == kSentinel, "p_moe_combine out2 overwritten at t=%u i=%u", t, i);
          }
        }
      }
    }
    rt.free(d_out2);
    rt.free(d_out);
    rt.free(d_rl);
    rt.free(d_s);
    rt.free(d_w);
    rt.free(d_inv);
    rt.free(d_y);
  }

  // 2. p_hc_mix and p_f16_to_bf16: unsplit vs split with x16p mirror and partial pp->n < r1.
  {
    auto *d_R = static_cast<float *>(rt.alloc_host((size_t)T * Q_HC_DIM * sizeof(float)));
    auto *d_rr = static_cast<float *>(rt.alloc_host((size_t)T * Q_HC * sizeof(float)));
    auto *d_gamma = static_cast<float *>(rt.alloc_host((size_t)Q_HC_DIM * sizeof(float)));
    auto *d_a = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_HC_DIM * sizeof(uint16_t)));
    auto *d_x16 = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(uint16_t)));
    auto *d_xb = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(uint16_t)));
    auto *d_x16p = static_cast<uint16_t *>(rt.alloc_host((size_t)T * Q_EMBD * sizeof(uint16_t)));

    for (size_t i = 0; i < (size_t)T * Q_HC_DIM; i++) {
      d_R[i] = normal(rng);
      d_a[i] = ggml_fp32_to_fp16(normal(rng));
    }
    for (size_t i = 0; i < (size_t)T * Q_HC; i++) d_rr[i] = 0.5f + std::fabs(normal(rng));
    for (size_t i = 0; i < Q_HC_DIM; i++) d_gamma[i] = normal(rng);

    auto ref_mix = [&](uint32_t t, uint32_t i) -> float {
      float acc = 0.0f;
      const size_t base = (size_t)t * Q_HC_DIM;
      for (uint32_t s = 0; s < Q_HC; s++) {
        const float n = d_R[base + (size_t)s * Q_EMBD + i] * d_rr[t * Q_HC + s] * d_gamma[(size_t)s * Q_EMBD + i];
        acc += n * host_sigmoid(ggml_fp16_to_fp32(d_a[base + (size_t)i * Q_HC + s]));
      }
      return acc * Q_HC_MEAN;
    };

    for (bool with_peer : {false, true}) {
      const uint32_t r0 = with_peer ? 2 : 0, r1 = T;
      pp->n = 5;
      std::fill_n(d_x16, (size_t)T * Q_EMBD, kSentinel);
      std::fill_n(d_xb, (size_t)T * Q_EMBD, kSentinel);
      std::fill_n(d_x16p, (size_t)T * Q_EMBD, kSentinel);
      uint16_t *x16p = with_peer ? d_x16p : nullptr;
      list.launch(lib.get(card, "qwen4_35b_prompt", "p_hc_mix"),
                  {d_R, d_rr, d_gamma, d_a, pp, d_x16, d_xb, r0, r1, x16p}, Q_EMBD / 256, r1 - r0, 1, 64);
      list.synchronize();

      for (uint32_t t = 0; t < T; t++) {
        const bool active = t >= r0 && t < std::min(r1, pp->n);
        for (uint32_t i = 0; i < Q_EMBD; i++) {
          const size_t idx = (size_t)t * Q_EMBD + i;
          if (active) {
            const float ref = ref_mix(t, i);
            const float got16 = ggml_fp16_to_fp32(d_x16[idx]);
            const float want16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ref));
            const float gotb = bf16_to_f32(d_xb[idx]);
            const float wantb = bf16_to_f32(f32_to_bf16(ref));
            EXPECT(std::fabs(got16 - want16) <= 2e-3f, "p_hc_mix x16 mismatch at t=%u i=%u", t, i);
            EXPECT(std::fabs(gotb - wantb) <= 2e-2f, "p_hc_mix xb mismatch at t=%u i=%u", t, i);
            if (with_peer) EXPECT(d_x16p[idx] == d_x16[idx], "p_hc_mix x16p mirror mismatch at t=%u i=%u", t, i);
          } else {
            EXPECT(d_x16[idx] == kSentinel, "p_hc_mix x16 wrote out of bounds at t=%u i=%u", t, i);
            EXPECT(d_xb[idx] == kSentinel, "p_hc_mix xb wrote out of bounds at t=%u i=%u", t, i);
            if (with_peer) EXPECT(d_x16p[idx] == kSentinel, "p_hc_mix x16p wrote out of bounds at t=%u i=%u", t, i);
          }
        }
      }
    }

    // p_f16_to_bf16: bit-identical conversion over [r0, min(r1, pp->n)), including subnormals and edge encodings.
    std::fill_n(d_x16, (size_t)T * Q_EMBD, static_cast<uint16_t>(0));
    std::fill_n(d_xb, (size_t)T * Q_EMBD, kSentinel);
    const uint16_t edges[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x3555, 0xc123};
    for (size_t i = 0; i < (size_t)T * Q_EMBD; i++) {
      d_x16[i] = i < sizeof(edges) / sizeof(edges[0]) ? edges[i] : ggml_fp32_to_fp16(normal(rng) * 10.0f);
    }
    // Also place edges inside active rows [2, 5).
    for (size_t j = 0; j < sizeof(edges) / sizeof(edges[0]); j++) d_x16[(size_t)2 * Q_EMBD + j] = edges[j];
    const uint32_t conv_r0 = 2, conv_r1 = T;
    pp->n = 5;
    list.launch(lib.get(card, "qwen4_35b_prompt", "p_f16_to_bf16"), {d_x16, pp, d_xb, conv_r0, conv_r1}, Q_EMBD / 512,
                conv_r1 - conv_r0, 1, 64);
    list.synchronize();
    for (uint32_t t = 0; t < T; t++) {
      const bool active = t >= conv_r0 && t < std::min(conv_r1, pp->n);
      for (uint32_t i = 0; i < Q_EMBD; i++) {
        const size_t idx = (size_t)t * Q_EMBD + i;
        if (active) {
          const uint16_t want = f32_to_bf16(ggml_fp16_to_fp32(d_x16[idx]));
          EXPECT(d_xb[idx] == want, "p_f16_to_bf16 bit mismatch at t=%u i=%u: got 0x%04x want 0x%04x", t, i, d_xb[idx],
                 want);
        } else {
          EXPECT(d_xb[idx] == kSentinel, "p_f16_to_bf16 overwrote sentinel at t=%u i=%u", t, i);
        }
      }
    }

    rt.free(d_x16p);
    rt.free(d_xb);
    rt.free(d_x16);
    rt.free(d_a);
    rt.free(d_gamma);
    rt.free(d_rr);
    rt.free(d_R);
  }

  rt.free(pp);
  std::printf("PASS\n");
  return 0;
}
