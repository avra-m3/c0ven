// Qwen prompt P2P: p_moe_combine row bounds and mirrors and
// p_hc_mix coalesced loads and bit-exact FP16 and BF16 peer mirrors.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "quant_reference.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t kExperts = 383;
constexpr uint16_t kSentinel = 0xa5a5;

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
  for (uint32_t used : {8u, 10u}) {
    const uint32_t embd = used == 8 ? Q_EMBD : 2560;
    const char *module = used == 8 ? "qwen4_35b_prompt" : "qwen4exp_prompt";
    const uint32_t yg_rows = T * used;
    auto *d_y = static_cast<uint16_t *>(rt.alloc_host((size_t)yg_rows * embd * sizeof(uint16_t)));
    auto *d_inv = static_cast<uint32_t *>(rt.alloc_host((size_t)T * used * sizeof(uint32_t)));
    auto *d_w = static_cast<float *>(rt.alloc_host((size_t)T * used * sizeof(float)));
    auto *d_s = static_cast<float *>(rt.alloc_host((size_t)T * embd * sizeof(float)));
    auto *d_rl = static_cast<float *>(rt.alloc_host((size_t)T * (kExperts + 1) * sizeof(float)));
    auto *d_out = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));
    auto *d_out2 = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));

    for (size_t i = 0; i < (size_t)yg_rows * embd; i++) d_y[i] = ggml_fp32_to_fp16(normal(rng));
    for (uint32_t t = 0; t < T; t++) {
      for (uint32_t k = 0; k < used; k++) {
        d_inv[t * used + k] = (t * 5u + k * 7u) % yg_rows;
        d_w[t * used + k] = normal(rng) * 0.25f;
      }
      for (uint32_t c = 0; c <= kExperts; c++) d_rl[t * (kExperts + 1) + c] = normal(rng);
      for (uint32_t i = 0; i < embd; i++) d_s[(size_t)t * embd + i] = normal(rng);
    }

    auto ref_val = [&](uint32_t t, uint32_t i) -> float {
      float acc = 0.0f;
      for (uint32_t k = 0; k < used; k++)
        acc += d_w[t * used + k] * ggml_fp16_to_fp32(d_y[(size_t)d_inv[t * used + k] * embd + i]);
      acc += host_sigmoid(d_rl[(size_t)t * (kExperts + 1) + kExperts]) * d_s[(size_t)t * embd + i];
      return ggml_fp16_to_fp32(ggml_fp32_to_fp16(acc));
    };

    struct Case {
      uint32_t n, r0, r1, y2_r0, y2_r1;
      bool use_out2;
    };
    const Case cases[] = {
        {5, 0, T, 0, T, true},
        {5, 1, 3, 3, T, true},
        {5, 3, T, 0, 3, true},
        {2, 3, T, 0, 3, true},
        {4, 0, T, 0, 0, false},
    };
    for (const Case &cs : cases) {
      pp->n = cs.n;
      std::fill_n(d_out, (size_t)T * embd, kSentinel);
      uint16_t *p2 = cs.use_out2 ? d_out2 : nullptr;
      if (p2) std::fill_n(p2, (size_t)T * embd, kSentinel);
      list.launch(lib.get(card, module, "p_moe_combine"),
                  {d_y, d_inv, d_w, d_s, d_rl, pp, d_out, p2, cs.r0, cs.r1, cs.y2_r0, cs.y2_r1, kExperts}, embd / 512, T, 1,
                  64);
      list.synchronize();
      for (uint32_t t = 0; t < T; t++) {
        const bool want_out = t < cs.n && t >= cs.r0 && t < cs.r1;
        const bool want_out2 = t < cs.n && t >= cs.y2_r0 && t < cs.y2_r1;
        for (uint32_t i = 0; i < embd; i++) {
          const size_t idx = (size_t)t * embd + i;
          if (want_out) {
            const float got = ggml_fp16_to_fp32(d_out[idx]);
            const float want = ref_val(t, i);
            EXPECT(std::fabs(got - want) <= 2e-3f, "p_moe_combine out mismatch at t=%u i=%u: %g vs %g", t, i, got,
                   want);
          } else {
            EXPECT(d_out[idx] == kSentinel, "p_moe_combine out overwritten outside [%u,%u) at t=%u i=%u", cs.r0,
                   std::min(cs.r1, cs.n), t, i);
          }
          if (!p2) continue;
          if (want_out2) {
            const float got = ggml_fp16_to_fp32(p2[idx]);
            const float want = ref_val(t, i);
            EXPECT(std::fabs(got - want) <= 2e-3f, "p_moe_combine out2 mismatch at t=%u i=%u: %g vs %g", t, i, got,
                   want);
            if (want_out) EXPECT(p2[idx] == d_out[idx], "p_moe_combine mirror bits differ at t=%u i=%u", t, i);
          } else {
            EXPECT(p2[idx] == kSentinel, "p_moe_combine out2 overwritten at t=%u i=%u", t, i);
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

  // 2. p_hc_mix: both sides of a split, including a partially filled last half.
  for (const uint32_t embd : {2048u, 2560u}) {
    const char *module = embd == 2048 ? "qwen4_35b_prompt" : "qwen4exp_prompt";
    const uint32_t dim = Q_HC * embd;
    auto *d_R = static_cast<float *>(rt.alloc_host((size_t)T * dim * sizeof(float)));
    auto *d_rr = static_cast<float *>(rt.alloc_host((size_t)T * Q_HC * sizeof(float)));
    auto *d_gamma = static_cast<float *>(rt.alloc_host((size_t)dim * sizeof(float)));
    auto *d_a = static_cast<uint16_t *>(rt.alloc_host((size_t)T * dim * sizeof(uint16_t)));
    auto *d_x16 = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));
    auto *d_xb = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));
    auto *d_xbp = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));
    auto *d_x16p = static_cast<uint16_t *>(rt.alloc_host((size_t)T * embd * sizeof(uint16_t)));

    for (size_t i = 0; i < (size_t)T * dim; i++) {
      d_R[i] = normal(rng);
      d_a[i] = ggml_fp32_to_fp16(normal(rng));
    }
    for (size_t i = 0; i < (size_t)T * Q_HC; i++) d_rr[i] = 0.5f + std::fabs(normal(rng));
    for (size_t i = 0; i < dim; i++) d_gamma[i] = normal(rng);

    auto ref_mix = [&](uint32_t t, uint32_t i) -> float {
      float acc = 0.0f;
      const size_t base = (size_t)t * dim;
      for (uint32_t s = 0; s < Q_HC; s++) {
        const float n = d_R[base + (size_t)s * embd + i] * d_rr[t * Q_HC + s] * d_gamma[(size_t)s * embd + i];
        acc += n * host_sigmoid(ggml_fp16_to_fp32(d_a[base + (size_t)i * Q_HC + s]));
      }
      return acc * Q_HC_MEAN;
    };

    // sigmoid(0) = 1/2. BF16(1.004) differs from BF16(FP16(1.004)) on both sides of the split.
    for (uint32_t t = 0; t < T; t++)
      for (uint32_t h = 0; h < Q_HC; h++) {
        d_R[(size_t)t * dim + h * embd] = 2.008f;
        d_rr[t * Q_HC + h] = 1.0f;
        d_gamma[h * embd] = 1.0f;
        d_a[(size_t)t * dim + h] = 0;
      }
    struct MixCase {
      uint32_t r0, r1;
      bool f16, bf16;
    };
    for (auto [r0, r1, f16, bf16] : {MixCase{0, T, false, false}, MixCase{0, T / 2, true, true},
                                    MixCase{T / 2, T, true, true}, MixCase{0, T, true, false},
                                    MixCase{0, T, false, true}}) {
      pp->n = 5;
      std::fill_n(d_x16, (size_t)T * embd, kSentinel);
      std::fill_n(d_xb, (size_t)T * embd, kSentinel);
      uint16_t *xbp = bf16 ? d_xbp : nullptr;
      uint16_t *x16p = f16 ? d_x16p : nullptr;
      if (x16p) std::fill_n(x16p, (size_t)T * embd, kSentinel);
      if (xbp) std::fill_n(xbp, (size_t)T * embd, kSentinel);
      list.launch(lib.get(card, module, "p_hc_mix"),
                  {d_R, d_rr, d_gamma, d_a, pp, d_x16, d_xb, r0, r1, x16p, xbp}, embd / 256, r1 - r0, 1, 64);
      list.synchronize();

      for (uint32_t t = 0; t < T; t++) {
        const bool active = t >= r0 && t < std::min(r1, pp->n);
        for (uint32_t i = 0; i < embd; i++) {
          const size_t idx = (size_t)t * embd + i;
          if (active) {
            const float ref = ref_mix(t, i);
            const float got16 = ggml_fp16_to_fp32(d_x16[idx]);
            const float want16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ref));
            const float gotb = test::from_bf16(d_xb[idx]);
            const float wantb = test::from_bf16(test::to_bf16(ref));
            EXPECT(std::fabs(got16 - want16) <= 2e-3f, "p_hc_mix x16 mismatch at t=%u i=%u", t, i);
            EXPECT(std::fabs(gotb - wantb) <= 2e-2f, "p_hc_mix xb mismatch at t=%u i=%u", t, i);
            if (i == 0) EXPECT(d_xb[idx] == test::to_bf16(1.004f), "p_hc_mix double rounding at t=%u", t);
            if (xbp) EXPECT(xbp[idx] == d_xb[idx], "p_hc_mix xbp mirror mismatch at t=%u i=%u", t, i);
            if (x16p) EXPECT(x16p[idx] == d_x16[idx], "p_hc_mix x16p mirror mismatch at t=%u i=%u", t, i);
          } else {
            EXPECT(d_x16[idx] == kSentinel, "p_hc_mix x16 wrote out of bounds at t=%u i=%u", t, i);
            EXPECT(d_xb[idx] == kSentinel, "p_hc_mix xb wrote out of bounds at t=%u i=%u", t, i);
            if (xbp) EXPECT(xbp[idx] == kSentinel, "p_hc_mix xbp wrote out of bounds at t=%u i=%u", t, i);
            if (x16p) EXPECT(x16p[idx] == kSentinel, "p_hc_mix x16p wrote out of bounds at t=%u i=%u", t, i);
          }
        }
      }
    }

    rt.free(d_xbp);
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
