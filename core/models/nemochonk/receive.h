#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace engine::nemochonk {

inline bool use_peer(auto &rt, auto &lib) {
  const char *no_p2p = std::getenv("ENGINE_NO_P2P");
  if (no_p2p && *no_p2p && std::strcmp(no_p2p, "0") != 0) {
    std::fprintf(stderr, "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory\n");
    return false;
  }
  std::string why;
  if (rt.peer_access(0, 1, &lib, &why)) return true;
  std::fprintf(stderr, "engine: no peer access between cards 0 and 1 (%s); exchanges go through host memory\n",
               why.c_str());
  return false;
}

struct Receives {
  uint16_t *embedding;
  float *remote;

  // Each card receives half a BF16 embedding and a full FP32 projection.
  // The local block remains in VRAM for the layer outputs.
  void allocate_receives(auto &rt, uint32_t card, bool peer, uint16_t *block, size_t elements) {
    embedding = peer ? block : static_cast<uint16_t *>(rt.alloc_host(elements / 2 * sizeof(uint16_t)));
    const size_t bytes = elements * sizeof(float);
    remote = static_cast<float *>(peer ? rt.alloc_device(card, bytes) : rt.alloc_host(bytes));
  }
};

}  // namespace engine::nemochonk
