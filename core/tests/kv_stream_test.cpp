#include <array>
#include <stdexcept>

#include "models/shared/kv_stream.h"
#include "step.h"
#include "test_util.h"

int main() {
  using engine::shared::KvRing;
  struct Pins {
    std::array<uint8_t, 512> data{};
    size_t calls = 0;
    void *alloc_host(size_t bytes) {
      EXPECT(bytes == data.size(), "wrong pinned KV size");
      ++calls;
      return data.data();
    }
  } pins;
  engine::shared::KvHost host;
  auto *dst = host.bind(4, pins.data.size(), pins);
  EXPECT(host.bind(4, pins.data.size(), pins) == dst && pins.calls == 1, "pinned KV duplicated on wake");
  try {
    host.bind(4, 256, pins);
    EXPECT(false, "changed the shape of a host plane on wake");
  } catch (const std::logic_error &) {}
  const std::array<uint8_t, 2> values{123, 251};
  engine::shared::flush_dec_kv(dst, 10, 25, values.data(), 1, 2);
  EXPECT(dst[40] == 0 && dst[41] == 123 && dst[42] == 251 && dst[43] == 0, "wrong KV flush offset");
  try {
    engine::shared::flush_dec_kv(dst, 10, 27, values.data(), 1, 2);
    EXPECT(false, "flushed across a noncontiguous page");
  } catch (const std::logic_error &) {}
  for (bool staged : {false, true}) {
    KvRing ring(2, 8, 12, 2, 2, staged);
    const std::array<uint32_t, 8> ids{4, 5, 0, 1, 6, 7, 2, 3};
    ring.map(0, 0, ids);
    ring.map(1, 0, ids);
    const auto cold = [&](unsigned p) { return 4 + (staged ? p : ids[p]); };
    EXPECT(ring.table(0)[0] == cold(0), "cold page translation");
    EXPECT(ring.changes().size() == 2 && ring.changes().empty(), "dirty range per slot");
    const auto fetch = ring.kvs_claim(0, 1, 4);
    EXPECT(fetch.size() == 1 && fetch[0].page == 4 && fetch[0].ring == 0, "partial prefix load");
    EXPECT(ring.kvs_claim(0, 5, 3).empty(), "same-page re-claim");
    EXPECT(ring.table(0)[0] == 0 && ring.table(0)[1] == 1, "paired allocation");
    ring.kvs_claim(1, 0, 1);
    ring.kvs_claim(0, 8, 17);
    EXPECT(ring.table(0)[0] == cold(0) && ring.table(0)[5] == 1 && ring.table(0)[6] == 0,
           "a long prompt wraps only its own ring");
    EXPECT(ring.table(1)[0] == 2, "slot isolation");
    ring.invalidate(std::array<uint32_t, 2>{2, 4});
    EXPECT(!ring.hot(0, 6) && !ring.hot(1, 0) && ring.hot(0, 5), "invalidate physical aliases");
    ring.kvs_drop(0, 6);
    EXPECT(ring.table(0)[5] == cold(5), "drop prefix");
    ring.kvs_claim(0, 1, 1);
    ring.map(0, 0, std::array<uint32_t, 1>{8});
    EXPECT(!ring.hot(0, 0) && ring.physical(0, 0) == 8, "copy-on-write remap");
    try {
      ring.map(1, 0, std::array<uint32_t, 1>{5});
      EXPECT(false, "accepted a different page class");
    } catch (const std::invalid_argument &) {}
  }
}
