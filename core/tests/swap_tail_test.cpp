// Level 1: Qwen swap candidates and staging ownership, with one byte per expert. No card.
#include <set>

#include "models/shared/qwen-family/swap_tail.h"
#include "test_util.h"

using engine::qwen_family::SwapTail;

int main() {
  uint8_t bytes[24] = {};
  std::vector<uint8_t *> pieces;
  for (auto &b : bytes) pieces.push_back(&b);
  uint8_t other = 99;
  uint8_t *spare = &other;
  {
    const int32_t slots[] = {2, -1, 3, 1, -1, 0};
    const float use[] = {1.25f, 0, 1.25f, 0.5f, 9, 1.5f};
    std::vector<uint32_t> in;
    const auto out = engine::qwen_family::swap_order(slots, use, in);
    EXPECT(in == std::vector<uint32_t>({4, 1}), "uncached order");
    EXPECT(out == std::vector<uint32_t>({3, 0, 2, 5}), "coldest cached first, ties by ID");

    SwapTail tail;
    auto free = std::span(pieces).last(4);
    *tail.seed(free, 0, 5) = 5;
    *tail.seed(free, 1, 2) = 2;
    // 3 is leaving now. Keep 2; the colder 0 replaces 5.
    auto remaining = std::span(out).subspan(1);
    auto r = tail.candidate(free, remaining);
    EXPECT(r.expert == 0 && r.to && *r.to == 5, "wrong expert or position");
    EXPECT(!tail.take(free, 5, spare) && !tail.take(free, 0, spare), "old or unfinished copy visible");
    r.run([&](uint32_t e, uint8_t *p) {
      EXPECT(e == 0 && !tail.take(free, 0, spare), "published before copy");
      *p = 42;
    });
    EXPECT(!tail.candidate(free, remaining).to, "read past the cold set");
    EXPECT(tail.take(free, 0, spare) && spare == r.to && *spare == 42, "eviction missed a completed read");
    EXPECT(!tail.take(free, 0, spare) && *free.back() == 99, "spare inherited the tag");
    EXPECT(tail.take(free, 2, spare) && *spare == 2, "lost a second candidate");

    *tail.save(free, 4, 0) = 4;
    *tail.save(free, 1, 1) = 1;
    EXPECT(!tail.save(free, 7, 2), "two promotions wrote one piece in the same round");
    *tail.save(free, 6, 0) = 6;
    EXPECT(!tail.take(free, 4, spare), "overwritten promotion still present");
    EXPECT(tail.take(free, 1, spare) && *spare == 1, "second eviction of a recent promotion");
  }
  {
    SwapTail tail;
    auto free = std::span(pieces).last(4);
    *tail.seed(free, 0, 10) = 10;
    *tail.seed(free, 1, 11) = 11;
    *tail.save(free, 12, 0) = 12;
    *tail.save(free, 13, 1) = 13;
    // Free order: 13,11,12,10. The first miss must not overwrite the second victim.
    const uint32_t victims[] = {14, 13, 10};
    EXPECT(tail.evict(free, victims) == std::vector<uint32_t>({0}), "KV read a present victim");
    *free[0] = 14;
    EXPECT(*free[1] == 13 && *free[2] == 10, "KV used the wrong bytes");
    EXPECT(tail.take(free.last(1), 12, spare) && *spare == 12, "KV lost a displaced copy");
    EXPECT(!tail.take(free, 11, spare) && !tail.take(free, 13, spare) && !tail.take(free, 10, spare),
           "a refill exposed a stale tag");
  }
  for (size_t n = 0; n <= pieces.size(); n++) {
    SwapTail tail;
    auto free = std::span(pieces).last(n);
    std::set<uint8_t *> used;
    for (uint32_t i = 0; i < 24; i++) {
      if (auto *p = tail.seed(free, i, i)) EXPECT(used.insert(p).second, "seed aliases at %zu", n);
      if (auto *p = tail.save(free, i + 24, i)) EXPECT(used.insert(p).second, "promotion aliases at %zu", n);
    }
    EXPECT(used.size() == std::min<size_t>(16, n), "wrong budget for %zu free", n);
    for (auto *p : used) EXPECT(std::find(free.begin(), free.end(), p) != free.end(), "outside the free tail");
    const uint32_t cold[] = {60};
    auto r = tail.candidate(free, cold);
    EXPECT(n ? used.count(r.to) : !r.to, "prefill outside the budget at %zu", n);
  }
  std::printf("swap_tail_test: ok\n");
  return 0;
}
