#include "models/nemochonk/model.h"
#include "test_util.h"

int main() {
  using engine::nemochonk::active_cards;
  const auto limit = engine::Options{}.max_cards;
  EXPECT(active_cards(1, 2, false) == 1, "one-card profile activated the second visible card");
  EXPECT(active_cards(2, 1, false) == 1, "one visible card with a two-card limit");
  EXPECT(active_cards(limit, 1, false) == 1, "default on one card");
  EXPECT(active_cards(limit, 2, true) == 2, "default with MTP");
  for (uint32_t n = 1; n <= limit; ++n) {
    EXPECT(active_cards(limit, n, false) == n, "Nano must use each selected card");
    EXPECT(active_cards(n, limit, true) == n, "NextN must run on the final group");
  }
  auto reject = [](uint32_t max, uint32_t visible, bool draft) {
    try {
      active_cards(max, visible, draft);
      EXPECT(false, "accepted max=%u visible=%u draft=%d", max, visible, draft);
    } catch (const std::exception &) {
    }
  };
  reject(limit, 0, false);
  reject(0, 2, false);
  reject(limit + 1, 2, false);
  reject(limit, limit + 1, false);

  using engine::nemochonk::expert_budget;
  constexpr uint64_t gb = 1ull << 30;
  EXPECT(expert_budget(24 * gb, 14 * gb, 4 * gb, gb) == 13 * gb, "underfilled cache hid free memory");
  EXPECT(expert_budget(24 * gb, 10 * gb, 0, gb) == 13 * gb, "empty placement changed the budget");
  EXPECT(expert_budget(16 * gb, 15 * gb, 4 * gb, gb) == 4 * gb, "full card budget");
  EXPECT(!expert_budget(16 * gb, 15 * gb, 0, 2 * gb), "reserve exceeds free memory");
  EXPECT(!expert_budget(16 * gb, 15 * gb, gb, UINT64_MAX), "reserve wrapped");
}
