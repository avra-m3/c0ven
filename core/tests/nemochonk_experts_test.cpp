// Nano prompt staging and split execution without a card.
#include "models/nemochonk/staging.h"
#include "models/nemochonk/submission.h"
#include "test_util.h"

namespace {
using namespace engine::nemochonk;

void capacity() {
  EXPECT(StageBuffers::fits(10, 0) && !StageBuffers::fits(11, 0) && !StageBuffers::fits(132, 0) &&
         !StageBuffers::fits(8, 503), "whole-layer prefetch must fit the staging allocation");
  for (size_t cards : {1, 2}) {
    const auto planned = 10 * 3342336ul / cards;
    EXPECT(StageBuffers::bytes / cards == planned, "%zu cards: staging %zu bytes/card, planned %zu",
           cards, StageBuffers::bytes / cards, planned);
  }
  auto check = [](unsigned host, unsigned disk, unsigned slots) {
    const auto width = std::min(slots / 2, StageBuffers::half);
    const auto needed = (host + StageBuffers::half - 1) / StageBuffers::half + (disk + width - 1) / width;
    EXPECT(StageBuffers::batches(slots) >= needed, "%u host, %u disk need %u batches, have %u",
           host, disk, needed, StageBuffers::batches(slots));
  };
  check(8, 503, 10);
  for (unsigned slots : {2, 7, 10, 64})
    for (unsigned host = 0; host <= 512; ++host) check(host, 512 - host, slots);
}
void submission() {
  struct List {
    bool fail = false, pending = false, drained = false;
    void execute() {
      if (fail) throw std::runtime_error("submit");
      pending = true;
    }
    void synchronize() {
      EXPECT(!pending, "drained before releasing waits");
      drained = true;
    }
  };
  for (unsigned fail : {0, 1, 2, 3}) {
    List lists[2];
    if (fail < 2) lists[fail].fail = true;
    unsigned released = 0;
    try {
      submit_lists(nullptr, 2, [&](unsigned c) -> List & { return lists[c]; },
                   [&] { throw std::runtime_error("feed"); },
                   [&](unsigned submitted) {
                     for (unsigned c = 0; c < submitted; ++c) lists[c].pending = false;
                     released = submitted;
                     return fail != 3;
                   });
      EXPECT(false, "lost submission error");
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()) == (fail < 2 ? "submit" : "feed"), "lost original error");
    }
    EXPECT(released == std::min(fail, 2u), "failed at %u, released %u lists", fail, released);
    EXPECT(engine::ze::queue_stuck() == (fail == 3), "wrong queue state");
    for (unsigned c = 0; c < 2; ++c)
      EXPECT(lists[c].drained == (c < fail && fail != 3), "wrong drain on card %u", c);
  }
}
}  // namespace

int main() {
  capacity();
  submission();
}
