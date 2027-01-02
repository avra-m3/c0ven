// Qwen checkpoint runs for one card, two cards and a group that holds only part of the model.
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "models/shared/qwen-family/card.h"
#include "models/shared/qwen-family/fixed_state.h"
#include "models/shared/qwen-family/page_runs.h"
#include "test_util.h"

namespace {

using namespace engine::qwen_family;

struct Span {
  uint8_t *at;
  uint64_t bytes;
  bool host;
  bool operator==(const Span &) const = default;
};

void check(uint32_t cards, uint32_t c, bool streamed) {
  Shape shape{};
  shape.att_key = 256;
  shape.idx_d = 128;
  Runtime::Card card;
  card.c = c;
  card.C = cards;
  card.l0 = 0;
  card.l1 = 3;
  card.nkv = 2 / cards;
  card.layers.resize(3);  // attention, recurrent, attention
  std::array<std::array<std::vector<uint8_t>, 6>, 2> buffers;
  std::vector<Span> expected, actual;
  const uint32_t pages[] = {0, 1, 2, 5};
  const uint32_t kv = 4 * card.nkv * 272, raw = 4 * 136, pooled = 128 * 4;
  for (uint32_t i = 0; i < 2; i++) {
    auto &L = card.layers[2 * i];
    auto &b = buffers[i];
    for (auto &region : b) region.resize(6 * kv);
    L.attn = true;
    L.kc = b[0].data();
    L.vc = b[1].data();
    L.khost = b[2].data();
    L.vhost = b[3].data();
    L.raw = b[4].data();
    L.pooled = reinterpret_cast<float *>(b[5].data());

    // K and V keep the page IDs; the indexer stores only this card's pages, at local page p / cards.
    auto runs_0125 = [&](uint8_t *p, uint32_t bytes, bool host) {
      expected.push_back({p, 3 * bytes, host});
      expected.push_back({p + 5 * bytes, bytes, host});
    };
    runs_0125(streamed ? L.khost : L.kc, kv, streamed);
    runs_0125(streamed ? L.vhost : L.vc, kv, streamed);
    for (auto [p, bytes] : {std::pair{b[4].data(), raw}, std::pair{b[5].data(), pooled}}) {
      if (cards == 1) {
        runs_0125(p, bytes, false);
      } else if (c == 0) {
        expected.push_back({p, 2 * bytes, false});  // pages 0 and 2
      } else {                                      // pages 1 and 5
        expected.push_back({p, bytes, false});
        expected.push_back({p + 2 * bytes, bytes, false});
      }
    }
  }
  for_page_runs(card, shape, streamed, pages, 4, [&](uint8_t *at, uint64_t bytes, bool host) {
    actual.push_back({at, bytes, host});
  });
  EXPECT(actual == expected, "checkpoint runs differ: card %u of %u, streamed = %d", c, cards, streamed);
}

void check_group() {
  Shape shape{};
  shape.att_key = 256;
  shape.idx_d = 128;
  Runtime::Card card;
  card.c = 0;
  card.C = 1;
  card.l0 = 2;
  card.l1 = 3;  // excludes layer 0 (attention) and layer 1 (PLE)
  card.nkv = 2;
  card.ple_stride = 64;
  card.layers.resize(4);
  card.layers[0].attn = true;
  card.layers[1].conv_stride = 16;
  card.layers[1].S_stride = 32;
  card.layers[2].attn = true;
  card.layers[3].conv_stride = 16;
  card.layers[3].S_stride = 32;
  std::vector<uint8_t> buf(4 * 2 * 272);
  card.layers[2].kc = buf.data();
  card.layers[2].vc = buf.data();
  card.layers[2].raw = buf.data();
  card.layers[2].pooled = reinterpret_cast<float *>(buf.data());
  uint32_t page = 0;
  size_t page_calls = 0;
  for_page_runs(card, shape, false, &page, 1, [&](uint8_t *, uint64_t, bool) { page_calls++; });
  EXPECT(page_calls == 4, "grouped card should emit 4 runs for its single attention layer");
  std::vector<Runtime::Card *> cards = {&card};
  EXPECT(fixed_state_bytes(cards) == 0, "card without layer 1 or held GDN has zero fixed state");
  card.l0 = 1;
  EXPECT(fixed_state_bytes(cards) == (16 + 32 + 64) * 4, "card holding layer 1 includes PLE");
}

void check_checkpoint() {
  struct Queue {
    unsigned &issued;
    unsigned waits = 0;
    bool fail = false;
    void copy(void *dst, const void *src, size_t n) {
      ++issued;
      std::memcpy(dst, src, n);
    }
    void synchronize() {
      ++waits;
      EXPECT(issued == 6, "wait before both ranks submitted");
      if (fail) throw std::runtime_error("wait");
    }
  };
  struct Card {
    Queue *up;
    uint32_t l0 = 0, l1 = 1, ple_stride = 1;
    uint32_t data[3]{}, *ple_hist = data + 2;
    struct Layer {
      uint32_t *conv_state, *S;
      uint32_t conv_stride = 1, S_stride = 1;
      bool attn = false;
    } layers[1]{{data, data + 1}};
    bool holds(uint32_t) const { return true; }
  };
  unsigned issued = 0;
  Queue a{issued}, b{issued};
  Card first{&a}, second{&b};
  std::array cards{&first, &second};
  std::array<uint32_t, 6> input{1, 2, 3, 4, 5, 6}, output{};
  uint8_t bounce[sizeof(input)];
  write_fixed_state_staged(cards, 0, reinterpret_cast<uint8_t *>(input.data()), bounce);
  EXPECT(first.data[2] == 3 && second.data[0] == 4, "checkpoint is not card-major");
  issued = 0;
  read_fixed_state_staged(cards, 0, reinterpret_cast<uint8_t *>(output.data()), bounce);
  EXPECT(input == output && a.waits == 2 && b.waits == 2, "checkpoint did not round trip in one batch");
  a.fail = true;
  try {
    upload_all(cards, [&](Card *card) {
      if (card == &second) throw std::invalid_argument("append");
    });
    EXPECT(false, "lost append failure");
  } catch (const std::invalid_argument &) {
    EXPECT(a.waits == 3 && b.waits == 3, "failed submission or wait skipped another rank");
  }
}

}  // namespace

int main() {
  for (uint32_t cards : {1u, 2u})
    for (uint32_t c = 0; c < cards; c++)
      for (bool streamed : {false, true}) check(cards, c, streamed);
  check_group();
  check_checkpoint();
  return 0;
}
