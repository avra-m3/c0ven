#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace engine::nemochonk {

// Only created during a drain. Peer imports refer to a whole USM allocation.
// Update the typed view and its owner's release list together on rollback.
class PeerBuffers {
 public:
  template <class T>
  void add(uint32_t card, T *&ptr, auto &owner) {
    auto it = std::find_if(owner.begin(), owner.end(), [ptr](const auto &a) { return a.ptr == ptr; });
    if (it == owner.end()) throw std::logic_error("unowned Nano peer buffer");
    add(card, ptr, &it->ptr);
  }

  template <class T>
  void add(uint32_t card, T *&ptr, void **entry = nullptr) {
    buffers_.push_back({card, ptr, 0, [&ptr, entry](void *p) {
      ptr = static_cast<T *>(p);
      if (entry) *entry = p;
    }});
  }

  void release(auto &rt) {
    for (auto &b : buffers_) {
      b.bytes = rt.allocation_size(b.ptr);
      rt.free(b.ptr);
      b.set(nullptr);
      b.ptr = nullptr;
    }
  }

  void restore(auto &rt) {
    for (auto &b : buffers_)
      if (!b.ptr) {
        b.ptr = rt.alloc_usm(b.card, b.bytes);
        b.set(b.ptr);
      }
  }

 private:
  struct Buffer {
    uint32_t card;
    void *ptr;
    size_t bytes;
    std::function<void(void *)> set;
  };
  std::vector<Buffer> buffers_;
};

struct Receives {
  uint16_t *embedding;
  float *remote;

  // Each card receives half a BF16 embedding and a full FP32 projection.
  // The local block remains in VRAM for the layer outputs.
  void allocate_receives(auto &rt, uint32_t card, bool peer, uint16_t *block, size_t elements) {
    embedding = peer ? block : static_cast<uint16_t *>(rt.alloc_host(elements / 2 * sizeof(uint16_t)));
    const size_t bytes = elements * sizeof(float);
    remote = static_cast<float *>(peer ? rt.alloc_usm(card, bytes) : rt.alloc_host(bytes));
  }
};

}  // namespace engine::nemochonk
