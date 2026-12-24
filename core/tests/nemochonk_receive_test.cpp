#include "models/nemochonk/receive.h"
#include "test_util.h"

namespace {
constexpr size_t elements = 8 * 3072;
struct Runtime {
  bool accessible;
  unsigned probes = 0;
  uint16_t block[elements];
  float device[elements], host[elements];
  uint16_t half[elements / 2];

  bool peer_access(uint32_t a, uint32_t b, Runtime *lib, std::string *) {
    EXPECT(a == 0 && b == 1 && lib == this, "wrong probe arguments");
    ++probes;
    return accessible;
  }
  void *alloc_device(uint32_t card, size_t bytes) {
    EXPECT(card == 1 && bytes == sizeof(device), "wrong device receive");
    return device;
  }
  void *alloc_host(size_t bytes) {
    if (bytes == sizeof(half)) return half;
    EXPECT(bytes == sizeof(host), "wrong host receive");
    return host;
  }
};

void check(const char *disable, bool accessible, bool peer, unsigned probes) {
  EXPECT(!(disable ? setenv("ENGINE_NO_P2P", disable, 1) : unsetenv("ENGINE_NO_P2P")), "set peer override");
  Runtime rt;
  rt.accessible = accessible;
  engine::nemochonk::Receives recv;
  recv.allocate_receives(rt, 1, engine::nemochonk::use_peer(rt, rt), rt.block, elements);
  EXPECT(recv.embedding == (peer ? rt.block : rt.half), "wrong embedding receive, expected %s", peer ? "VRAM" : "host");
  EXPECT(recv.remote == (peer ? rt.device : rt.host), "wrong projection receive");
  EXPECT(rt.probes == probes, "peer probes: %u", rt.probes);
}
}  // namespace

int main() {
  check("1", true, false, 0);
  check("yes", true, false, 0);
  check(nullptr, false, false, 1);
  check("", true, true, 1);
  check("0", true, true, 1);
}
