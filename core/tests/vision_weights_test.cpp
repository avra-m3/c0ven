// Driver copy sources, reuse order and fallback of the shared vision stages without a card.
#include <sys/mman.h>

#include <array>
#include <cstring>
#include <vector>

#include "models/shared/qwen-family/vision.h"
#include "models/shared/vision_weights.h"
#include "test_util.h"

namespace {

struct Runtime {
  std::vector<uint8_t> pinned;
  bool fail = false;
  void free(void *) { pinned.clear(); }
  void *alloc_host(size_t size) {
    if (fail) throw std::bad_alloc();
    pinned.resize(size);
    return pinned.data();
  }
};

void check_prompt() {
  auto accepts = [](uint32_t chunk, uint32_t width) {
    try {
      engine::qwen_family::check_vision_input(chunk, width);
      return true;
    } catch (const std::runtime_error &) {
      return false;
    }
  };
  EXPECT(!accepts(0, 64) && !accepts(2, 64) && accepts(3, 64), "wrong minimum prompt chunk");
  EXPECT(!accepts(3, 0) && !accepts(3, 96), "invalid projection width");
}

void check_retry() {
  std::array<uint8_t, 4096> slab;
  engine::HostPool pool({slab.size(), [&](void *, size_t, int, int) { return slab.data(); },
                         [](void *, size_t) { return 0; }});
  Runtime rt;
  engine::shared::VisionWeights w;
  for (uint64_t bytes : {uint64_t{0}, UINT64_MAX}) {
    try {
      w.allocate(rt, pool, slab.size(), {256, bytes});
      EXPECT(false, "accepted invalid stage");
    } catch (const std::invalid_argument &) {
      EXPECT(!w.size() && !w.largest(), "invalid stage left weights");
    }
  }
  rt.fail = true;
  try {
    w.allocate(rt, pool, slab.size(), {512, 256});
    EXPECT(false, "ignored failed allocation");
  } catch (const std::bad_alloc &) {
    EXPECT(!w.size() && !pool.total_mapped_bytes(), "failed allocation kept a slab");
  }
  rt.fail = false;
  w.allocate(rt, pool, slab.size(), {512, 256});
  EXPECT(w.size() == 768 && w.largest() == 512 && w.at(1) == slab.data() + 512, "stale sizes on retry");
}

void check_priority(size_t pages) {
  using namespace engine;
  constexpr size_t page = 4096;
  std::array<uint8_t, 2 * page> ram;
  size_t used = 0;
  HostPool pool({page,
                 [&](void *, size_t n, int, int) -> void * {
                   if (used + n > pages * page) return MAP_FAILED;
                   used += n;
                   return ram.data() + used - n;
                 },
                 [](void *, size_t) { return 0; }});
  Options opt;
  constexpr uint64_t slot = 300;
  opt.checkpoints = 2;
  opt.checkpoint_huge_bytes = page;
  EXPECT(!shared::vision_budget(pool, opt, slot, page) && !used, "reserved pages with vision disabled");
  opt.hugetlb_vision = true;
  opt.checkpoints = 0;
  EXPECT(shared::vision_budget(pool, opt, slot, page) == page && !used, "claimed an empty checkpoint pool");
  opt.checkpoints = 2;
  opt.checkpoint_huge_bytes = 0;
  EXPECT(shared::vision_budget(pool, opt, slot, page) == page && !used, "claimed disabled checkpoint pages");
  opt.checkpoint_huge_bytes = page;
  const auto budget = shared::vision_budget(pool, opt, slot, page);
  auto *vision = shared::vision_slab(pool, budget, 512);
  Runtime rt;
  LoadInfo info;
  shared::CheckpointSlab ck;
  std::vector<uint8_t *> slots;
  ck.allocate(rt, &pool, page, UINT64_MAX, info, opt.checkpoints, slot, slots);
  EXPECT((vision != nullptr) == (pages == 2), "vision consumed a checkpoint page");
  if (pages) {
    EXPECT(slots[0] == ram.data() && slots[1] == ram.data() + 512, "wrong checkpoint reservation");
    EXPECT(info.huge_pages_mapped_bytes == pages * page, "wrong mapped total");
  } else {
    EXPECT(!budget && !info.checkpoint_huge_bytes, "missing fallback");
  }
  ck.release(rt, &pool, info, slots);
  EXPECT(info.huge_pages_mapped_bytes == (vision ? page : 0), "checkpoint release lost vision pages");
}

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
  check_prompt();
  check_retry();
  for (size_t pages = 0; pages <= 2; ++pages) check_priority(pages);
  exercise(0, true);
  exercise(2048, true);
  exercise(4096, false);
  exercise(4096, true);
}
