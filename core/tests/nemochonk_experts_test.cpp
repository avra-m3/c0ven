// Nano prompt staging and split execution without a card.
#include "models/nemochonk/staging.h"
#include "test_util.h"

namespace {
using namespace engine::nemochonk;

void capacity() {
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
}  // namespace

int main() {
  capacity();
}
