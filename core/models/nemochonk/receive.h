#pragma once

#include <cstddef>
#include <cstdint>

namespace engine::nemochonk {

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
