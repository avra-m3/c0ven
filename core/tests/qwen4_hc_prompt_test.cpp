// The prompt HC epilogues against sparse BF16 products, including a split row range and its two output copies.
#include <algorithm>
#include <bit>
#include <cmath>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t bf(float x) { const auto u = std::bit_cast<uint32_t>(x); return (u + 0x7fff + ((u >> 16) & 1)) >> 16; }
float fb(uint16_t x) { return std::bit_cast<float>((uint32_t)x << 16); }
uint32_t down_col(uint32_t n) { return (71 * n + 31) % Q_HC_DIM; }
uint32_t up_col(uint32_t n) { return (13 * n + n / Q_HC + 9) % Q_HC_LR; }

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List L(rt, 0, ze::List::immediate);
  constexpr uint32_t T = 32, N = Q_HC_LR + Q_HC;
  constexpr uint16_t guard = 0xffff;
  auto u16 = [&](size_t n) { return static_cast<uint16_t *>(rt.alloc_host(n * 2)); };
  auto f32 = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * 4)); };
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  auto *nb = u16(T * Q_HC_DIM), *lr = u16(T * Q_HC_LR);
  auto *down = u16(N * Q_HC_DIM), *up = u16(Q_HC_DIM * Q_HC_LR);
  auto *R = f32(T * Q_HC_DIM), *rr = f32(T * Q_HC), *gamma = f32(Q_HC_DIM), *inj = f32(T * Q_HC);
  auto *x = u16(T * Q_EMBD), *xb = u16(T * Q_EMBD), *xp = u16(T * Q_EMBD), *xbp = u16(T * Q_EMBD);
  std::fill_n(down, N * Q_HC_DIM, 0);
  std::fill_n(up, Q_HC_DIM * Q_HC_LR, 0);
  for (uint32_t n = 0; n < N; n++) down[n * Q_HC_DIM + down_col(n)] = bf(1.25f);
  for (uint32_t n = 0; n < Q_HC_DIM; n++) {
    up[n * Q_HC_LR + up_col(n)] = bf(2.4375f);
    gamma[n] = (n % 9 + 1) / 8.0f;
  }
  for (uint32_t t = 0; t < T; t++) {
    for (uint32_t s = 0; s < Q_HC; s++) rr[t * Q_HC + s] = (4 + (t + s) % 3) / 4.0f;
    for (uint32_t n = 0; n < Q_HC_DIM; n++) {
      const auto off = t * Q_HC_DIM + n;
      nb[off] = bf(((int)((t + 3 * n) % 31) - 15) / 8.0f);
      R[off] = ((t + 3 * n) % 17 + 1) / 8.0f;
    }
  }
  struct Range { uint32_t lo, hi, n, group; bool peer; };
  for (auto [lo, hi, n, group, peer] : {Range{0, T, 19, 32, false}, Range{7, 28, 25, 144, true},
                                       Range{7, 28, 4, 32, true}}) {
    *pp = {n, 0, 0, 0};
    std::fill_n(lr, T * Q_HC_LR, guard);
    std::fill_n(inj, T * Q_HC, -999.0f);
    for (auto p : {x, xb, xp, xbp}) std::fill_n(p, T * Q_EMBD, guard);
    L.launch(lib.get(0, "qwen4_35b_prompt", "p_hc_down_xmx"), {down, nb, pp, lr, inj, lo, hi},
             (N + 2 * group - 1) / (2 * group), (hi - lo + 15) / 16, 1, group);
    L.launch(lib.get(0, "qwen4_35b_prompt", "p_hc_up_mix_xmx"),
             {up, lr, R, rr, gamma, pp, x, xb, lo, hi, peer ? xp : nullptr, peer ? xbp : nullptr},
             Q_EMBD / 64, (hi - lo + 15) / 16, 1, 64);
    L.synchronize();
    for (uint32_t t = 0; t < T; t++) {
      const bool own = lo <= t && t < std::min(hi, n);
      for (uint32_t j = 0; j < N; j++) {
        const float y = 1.25f * fb(nb[t * Q_HC_DIM + down_col(j)]);
        if (j < Q_HC_LR) {
          const float a = y / 4;
          EXPECT(lr[t * Q_HC_LR + j] == (own ? bf(a / (1.0f + std::exp(-a))) : guard), "down %u,%u", t, j);
        } else {
          EXPECT(inj[t * Q_HC + j - Q_HC_LR] == (own ? y : -999.0f), "inject %u,%u", t, j);
        }
      }
      for (uint32_t i = 0; i < Q_EMBD; i++) {
        const uint32_t at = t * Q_EMBD + i;
        if (own) {
          float sum = 0;
          for (uint32_t s = 0; s < Q_HC; s++) {
            const uint32_t j = s * Q_EMBD + i;
            const float gate = ggml_fp16_to_fp32(ggml_fp32_to_fp16(2.4375f * fb(lr[t * Q_HC_LR + up_col(i * Q_HC + s)])));
            sum += R[t * Q_HC_DIM + j] * rr[t * Q_HC + s] * gamma[j] / (1.0f + std::exp(-gate));
          }
          const float want = sum / 4;
          EXPECT(std::fabs(ggml_fp16_to_fp32(x[at]) - want) <= 0.0005f * want, "fp16 mix %u,%u", t, i);
          EXPECT(std::fabs(fb(xb[at]) - want) <= 0.004f * want, "bf16 mix %u,%u", t, i);
        } else {
          EXPECT(x[at] == guard && xb[at] == guard, "wrote unowned row %u", t);
        }
        EXPECT(xp[at] == (peer ? x[at] : guard) && xbp[at] == (peer ? xb[at] : guard), "peer %u,%u", t, i);
      }
    }
  }
}
