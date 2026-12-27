// Driver copy sources, reuse order and fallback of the shared vision stages without a card.
#include <sys/mman.h>

#include <array>
#include <cstring>
#include <vector>

#include "models/shared/vision_weights.h"
#include "test_util.h"

namespace {

struct Runtime {
  std::vector<uint8_t> pinned;
  void *alloc_host(size_t size) {
    pinned.resize(size);
    return pinned.data();
  }
};

void exercise(uint64_t budget, bool mapped) {
  std::array<uint8_t, 4096> slab;
  engine::HostPool pool({slab.size(),
                         [&](void *, size_t, int, int) -> void * { return mapped ? slab.data() : MAP_FAILED; },
                         [](void *, size_t) { return 0; }});
  Runtime rt;
  engine::shared::VisionWeights w;
  w.allocate(rt, pool, budget, {256, 512, 256, 768, 256});
  const bool staged = mapped && budget >= slab.size();
  EXPECT(w.size() == 2048 && w.largest() == 768, "stage sizes");
  EXPECT(rt.pinned.size() == (staged ? 1536 : 2048), "wrong pinned allocation");
  for (uint32_t i = 0; i < 5; ++i) std::memset(w.at(i), 1 + i, w.bytes(i));
  unsigned waits = 0, copies = 0;
  for (uint32_t i = 0; i < 5; ++i) {
    for (uint32_t card = 0; card < 2; ++card) {
      const auto *src = w.source(
          i, card, 2,
          [&](uint32_t prev, uint32_t peer) {
            EXPECT(prev == i - 2 && peer == waits % 2 && !card, "waited on wrong transfer");
            ++waits;
          },
          [&](uint8_t *dst, const uint8_t *data, uint64_t bytes) {
            EXPECT(!card && i == copies && bytes == w.bytes(i), "repeat or incomplete copy");
            EXPECT(i < 2 || waits == 2 * (i - 1), "overwrote a slot before both transfers finished");
            EXPECT(pool.contains(data) && !pool.contains(dst), "wrong source or destination");
            ++copies;
            std::memcpy(dst, data, bytes);
          });
      EXPECT(!pool.contains(src) && src[0] == i + 1 && src[w.bytes(i) - 1] == i + 1, "wrong driver source");
    }
  }
  EXPECT(waits == (staged ? 6u : 0u) && copies == (staged ? 5u : 0u), "wrong transfer count");
}

}  // namespace

int main() {
  exercise(0, true);
  exercise(2048, true);
  exercise(4096, false);
  exercise(4096, true);
}
