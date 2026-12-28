// The Qwen4 drafter packs each prompt run's reachable attention inputs as BF16.
#include <algorithm>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

void features(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t taps, uint32_t k) {
  constexpr uint32_t E = Q_EMBD, rows = 14;
  const uint32_t stride = taps * E;
  constexpr uint16_t empty = 0xffff;
  auto *input = static_cast<uint16_t *>(rt.alloc_host(rows * E * sizeof(uint16_t)));
  auto *out = static_cast<uint16_t *>(rt.alloc_host(2 * STEP_MAX_RUN * stride * sizeof(uint16_t)));
  auto *step = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(2 * sizeof(PromptPlan)));
  auto *packed = static_cast<PromptPlan *>(rt.alloc_host(2 * sizeof(PromptPlan)));
  for (uint32_t i = 0; i < rows * E; i++) input[i] = static_cast<uint16_t>(i);
  auto check = [&](uint32_t dst, int src) {
    for (uint32_t slot = 0; slot < taps; slot++)
      for (uint32_t i = 0; i < E; i++) {
        const auto want = slot == k && src >= 0 ? input[src * E + i] : empty;
        EXPECT(out[dst * stride + slot * E + i] == want, "destination row %u, slot %u, column %u", dst, slot, i);
      }
  };
  step->nrows = 3;
  std::fill_n(out, 2 * STEP_MAX_RUN * stride, empty);
  list.launch(lib.get(0, "qwen4_35b_dflash", "df_feat"), {input, k, step, out, stride}, E / DF_FEAT_TILE, 4, 1, 64);
  list.synchronize();
  for (int r = 0; r < 4; r++) check(r, r < 3 ? r : -1);

  // The first suffix exceeds a decode run; the second follows it without padding.
  runs[0] = {11, 0, 0, 0};
  runs[1] = {3, 0, 1, 11};
  std::fill_n(out, 2 * STEP_MAX_RUN * stride, empty);
  packed[0] = {9, 2, 0, 0};
  packed[1] = {1, 2, 1, 9};
  list.launch(lib.get(0, "qwen4_35b_dflash", "p_df_feat"), {input, runs, k, packed, out, stride},
              E / DF_FEAT_TILE, rows, 2, 64);
  list.synchronize();
  for (int j = 0; j < 2 * STEP_MAX_RUN; j++) check(j, j < 9 ? j + 2 : j == 9 ? 13 : -1);
  rt.free(packed);
  rt.free(runs);
  rt.free(step);
  rt.free(out);
  rt.free(input);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  features(rt, lib, list, 2, 1);
  features(rt, lib, list, 6, 3);
}
