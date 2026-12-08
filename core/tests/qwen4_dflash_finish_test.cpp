// The DFlash residual and next norm at block boundaries and at packed head rows.
#include <algorithm>
#include <cmath>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t W = 4, E = Q_EMBD;
  auto f = [&](size_t n) { return static_cast<float *>(rt.alloc_host(4 * n)); };
  auto *p = f(2 * STEP_MAX_ROWS * E), *dyn = f(W * DF_KP), *base = f(4 * E), *w = f(E);
  auto *h = f(W * E), *out = f(W * E);
  auto *xb = static_cast<uint16_t *>(rt.alloc_host(2 * W * E));
  auto *plan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
  *plan = {};
  plan->nrows = 3;
  plan->rows[0].head = DRAFT_NO_HEAD;
  plan->rows[1].head = 1;
  plan->rows[2].row0 = 2;
  plan->rows[2].head = 0;
  for (uint32_t i = 0; i < 2 * STEP_MAX_ROWS * E; i++) p[i] = (int(i % 37) - 16) * 0.125f;
  for (uint32_t i = 0; i < W * DF_KP; i++) dyn[i] = (int(i % 7) - 2) * 0.125f;
  for (uint32_t i = 0; i < 4 * E; i++) base[i] = (int(i % 17) - 8) * 0.125f;
  for (uint32_t i = 0; i < E; i++) w[i] = 1.0f + (i % 3) * 0.25f;
  for (uint32_t C : {1u, 2u}) {
    for (bool packed : {false, true}) {
      std::fill_n(out, W * E, -999.0f);
      std::fill_n(h, W * E, 0.25f);
      std::fill_n(xb, W * E, 0xffff);
      list.launch(lib.get(0, "qwen4_35b_dflash", "df_finish_norm"),
                  {p, C, dyn, base, plan, h, w, out, packed ? nullptr : xb}, W, 1, 1, 256);
      list.synchronize();
      for (uint32_t t = 0; t < plan->nrows; t++) {
        const uint32_t dest = packed ? plan->rows[t].head : t;
        if (dest == DRAFT_NO_HEAD) continue;
        std::vector<float> want(E, 0.25f);
        double ss = 0;
        for (uint32_t d = 0; d < E; d++) {
          for (uint32_t tap = 0; tap < 2 && t >= plan->rows[t].row0 + tap; tap++) {
            float part = 0;
            for (uint32_t c = 0; c < C; c++) part += p[(c * STEP_MAX_ROWS + t - tap) * E + d];
            want[d] += part * (base[(2 + tap) * E + d] + dyn[t * DF_KP + (2 + tap) * DF_KP / 4 + d / DF_GROUP]);
          }
          if (!packed) EXPECT(h[t * E + d] == want[d], "residual at row %u, column %u", t, d);
          ss += want[d] * want[d];
        }
        for (uint32_t d = 0; d < E; d++) {
          const float expected = want[d] * w[d] / std::sqrt(float(ss / E) + DF_EPS);
          const float got = out[dest * E + d];
          EXPECT(std::abs(got - expected) < 2e-5f, "norm at row %u, column %u", t, d);
          if (!packed) EXPECT(xb[t * E + d] == ggml_fp32_to_bf16(got).bits, "BF16 copy at %u,%u", t, d);
        }
      }
      for (uint32_t i = (packed ? 2 : 3) * E; i < W * E; i++) EXPECT(out[i] == -999.0f, "padded output");
    }
  }
  for (auto x : {p, dyn, base, w, h, out}) rt.free(x);
  rt.free(plan);
  rt.free(xb);
}
