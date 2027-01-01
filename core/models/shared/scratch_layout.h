// Two-pass 256-byte-aligned scratch layout with disjoint-lifetime overlays.
#pragma once

#include <algorithm>
#include <cstdint>

#include "models/shared/align.h"

namespace engine::shared {

class ScratchLayout {
 public:
  explicit ScratchLayout(uint8_t *base = nullptr) : base_(base) {}

  template <class T>
  void take(T *&ptr, uint64_t count) {
    if (base_) ptr = reinterpret_cast<T *>(base_ + at_);
    at_ += align256(count * sizeof(T));
  }

  template <class... Branches>
  void overlay(Branches &&...branches) {
    const uint64_t start = at_;
    uint64_t peak = start;
    ((at_ = start, branches(*this), peak = std::max(peak, at_)), ...);
    at_ = peak;
  }

  uint64_t bytes() const { return at_; }

 private:
  uint8_t *base_;
  uint64_t at_ = 0;
};

}  // namespace engine::shared
