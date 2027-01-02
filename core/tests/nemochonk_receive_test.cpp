#include <cstdlib>

#include "models/nemochonk/receive.h"
#include "test_util.h"
#include "ze/library.h"

namespace {
constexpr size_t elements = 8 * 3072;
struct Runtime {
  uint16_t block[elements];
  float device[elements], host[elements];
  uint16_t half[elements / 2];

  void *alloc_usm(uint32_t card, size_t bytes) {
    EXPECT(card == 1 && bytes == sizeof(device), "wrong device receive");
    return device;
  }
  void *alloc_host(size_t bytes) {
    if (bytes == sizeof(half)) return half;
    EXPECT(bytes == sizeof(host), "wrong host receive");
    return host;
  }
};

void recover() {
  struct Pool {
    int before[2], after[2];
    uint32_t released = 0;
    size_t allocation_size(void *) const { return sizeof(int); }
    void free(void *p) {
      if (released == 1) throw std::runtime_error("injected release failure");
      EXPECT(p == before, "wrong release");
      ++released;
    }
    void *alloc_usm(uint32_t card, size_t bytes) {
      EXPECT(card == 1 && bytes == sizeof(int), "wrong restored peer allocation");
      return after;
    }
  } pool{};
  int *p = pool.before;
  void *other = p + 1;
  struct Entry { void *ptr; };
  std::vector<Entry> owner{{other}, {p}};
  engine::nemochonk::PeerBuffers buffers;
  buffers.add(1, p, owner);
  buffers.add(0, other);
  try {
    buffers.release(pool);
    EXPECT(false, "missed the release failure");
  } catch (const std::runtime_error &) {
    EXPECT(!p && !owner[1].ptr && other == pool.before + 1, "partially released peer views");
  }
  buffers.restore(pool);
  EXPECT(p == pool.after && owner[1].ptr == p && owner[0].ptr == other && other == pool.before + 1, "stale owner on recovery");
}

void check(const char *disable, bool accessible, bool peer, unsigned probes) {
  EXPECT(!(disable ? setenv("ENGINE_NO_P2P", disable, 1) : unsetenv("ENGINE_NO_P2P")), "set peer override");
  Runtime rt;
  unsigned calls = 0;
  engine::ze::PeerAccess decision;
  auto probe = [&](std::string *) { ++calls; return accessible; };
  EXPECT(decision.enabled(probe) == peer, "wrong initial peer decision");
  accessible = !accessible;
  engine::nemochonk::Receives recv;
  recv.allocate_receives(rt, 1, decision.enabled(probe), rt.block, elements);
  EXPECT(recv.embedding == (peer ? rt.block : rt.half), "wrong embedding receive, expected %s", peer ? "VRAM" : "host");
  EXPECT(recv.remote == (peer ? rt.device : rt.host), "wrong projection receive");
  EXPECT(calls == probes, "peer probes: %u", calls);
}
}  // namespace

int main() {
  recover();
  check("1", true, false, 0);
  check("yes", true, false, 0);
  check(nullptr, false, false, 1);
  check("", true, true, 1);
  check("0", true, true, 1);
}
