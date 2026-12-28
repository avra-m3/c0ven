// Decode producers and consumers must agree on the same rank order and signal exactly once.
#include "models/shared/decode_exchange.h"
#include "test_util.h"

using engine::shared::DecodeGroup;

int main() {
  float scratch[8], host[48], here[32], there[32];
  auto event = reinterpret_cast<ze_event_handle_t>(host);
  for (bool copy : {false, true}) {
    for (float *stage : {host, static_cast<float *>(nullptr)}) {
      const auto local = DecodeGroup{0, 1}.staged(scratch, stage, 16, 8, event, copy);
      EXPECT(local.rows == scratch && local.output == scratch, "single rank must stay local");
      EXPECT(!local.destination && !local.signal(), "single rank has no receiver");
    }
  }

  for (uint32_t rank : {0u, 1u}) {
    const DecodeGroup pair{rank, 2};
    float *mine = host + 16 + rank * 8;
    auto direct = pair.staged(scratch, host, 16, 8, event);
    EXPECT(direct.rows == host + 16 && direct.output == mine, "producer writes its own rank");
    EXPECT(!direct.destination && direct.signal() == event, "producer signals direct writes");

    auto copy = pair.staged(scratch, host, 16, 8, event, true);
    EXPECT(copy.rows == direct.rows && copy.output == scratch && copy.destination == mine, "stage from scratch");
    EXPECT(!copy.signal() && copy.ready == event, "the copy signals staged writes");

    for (uint32_t part : {0u, 1u}) {
      auto peer = pair.peer(here, there, part, 8, event);
      EXPECT(peer.rows == here + part * 16 && peer.output == peer.rows + rank * 8, "local peer block");
      EXPECT(peer.destination == there + part * 16 + rank * 8, "matching remote block");
      EXPECT(!peer.signal() && peer.ready == event, "the copy signals peer writes");
    }
  }
}
