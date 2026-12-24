#include "models/nemochonk/model.h"
#include "test_util.h"

int main() {
  using engine::nemochonk::active_cards;
  const auto limit = engine::Options{}.max_cards;
  EXPECT(active_cards(1, 2, false) == 1, "one-card profile activated the second visible card");
  EXPECT(active_cards(2, 1, false) == 1, "one visible card with a two-card limit");
  EXPECT(active_cards(limit, 1, false) == 1, "default on one card");
  EXPECT(active_cards(limit, 2, true) == 2, "default with MTP");
  EXPECT(active_cards(limit, 4, false) == 2, "Nano split must stop at two cards");
  auto reject = [](uint32_t max, uint32_t visible, bool draft) {
    try {
      active_cards(max, visible, draft);
      EXPECT(false, "accepted max=%u visible=%u draft=%d", max, visible, draft);
    } catch (const std::exception &) {
    }
  };
  reject(1, 2, true);
  reject(2, 1, true);
  reject(limit, 1, true);
  reject(limit, 0, false);
  reject(0, 2, false);
  reject(limit + 1, 2, false);
  reject(limit, limit + 1, false);
}
