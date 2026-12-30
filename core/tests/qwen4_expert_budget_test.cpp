// The cache and both prompt staging slots must fit even when no expert is cached.
#include "models/shared/qwen-family/expert_budget.h"
#include "test_util.h"

int main() {
  using engine::qwen_family::stage_rank;
  EXPECT(stage_rank(1, 0, 640, 640) == 0, "single rank");
  for (uint32_t r : {0u, 1u}) {
    EXPECT(stage_rank(2, r, 320, 640) == r, "equal slices");
    for (uint32_t n : {256u, 384u})
      EXPECT(stage_rank(2, r, n, 640) == 1 - r, "unequal staged slice");
  }
  const engine::qwen_family::ExpertBudget sizing{256, 128ull << 20, 2301952};
  const uint64_t staging = 2 * 256 * sizing.stage_per_expert + QUANT_FILE_PAD;
  for (uint64_t budget : {uint64_t(512) << 20, staging - 1}) {
    try {
      const auto n = sizing.fit(budget, -1);
      EXPECT(false, "accepted %llu bytes with %u cached experts", (unsigned long long)budget, n);
    } catch (const std::runtime_error &error) {
      const std::string message = error.what();
      EXPECT(message.find(std::to_string(budget)) != std::string::npos &&
                 message.find(std::to_string(staging)) != std::string::npos,
             "missing budget or requirement: %s", error.what());
    }
  }
  EXPECT(sizing.fit(staging, -1) == 0, "exact staging budget must fit");
  EXPECT(sizing.fit(sizing.experts * sizing.per_set, -1) == sizing.experts, "full cache needs no staging pad");
  const engine::qwen_family::ExpertBudget decode{sizing.experts, sizing.per_set, 0};
  EXPECT(decode.fit(0, -1) == 0, "decode without a cache needs no staging");
  const engine::qwen_family::ExpertBudget images{4, 1024, 64, 128};
  EXPECT(images.required(4) == 4 * 1024 + 256, "full cache omitted the projector");
  EXPECT(images.fit(4 * 1024, -1) < 4, "projector overcommitted a full cache");
  EXPECT(images.required(3) == 3 * 1024 + 256 + QUANT_FILE_PAD, "short expert slots must fit the projector");
  EXPECT(images.required(1) == 1024 + 384 + QUANT_FILE_PAD, "double-counted shared staging");
  const engine::qwen_family::ExpertBudget packed{4, 3 * 320, 32, 0, 2048};
  EXPECT(packed.required(2) == 2048 + 128 + QUANT_FILE_PAD, "charged a page per layer");
  EXPECT(packed.fit(4096, -1) == 4, "whole slab must fit");
  EXPECT(packed.fit(4096, 3) == 2, "smaller cache did not leave room for staging");
  const engine::qwen_family::ExpertBudget capped{2, 64, 64};
  try {
    capped.fit(128, 0);
    EXPECT(false, "the explicit cache limit left more staging than the budget");
  } catch (const std::runtime_error &) {
  }
  return 0;
}
