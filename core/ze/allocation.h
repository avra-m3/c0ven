// A USM allocation released before its runtime, including on a failed load.
#pragma once

#include <utility>

#include "ze/ze.h"

namespace engine::ze {

struct Allocation {
  Runtime &rt;
  void *ptr;  // peer migration can replace this address along with its typed view

  Allocation(Runtime &runtime, void *p = nullptr) : rt(runtime), ptr(p) {}
  Allocation(Allocation &&other) noexcept : rt(other.rt), ptr(other.release()) {}
  ~Allocation() { rt.release(ptr, "USM buffer"); }

  explicit operator bool() const { return ptr != nullptr; }
  uint8_t *get() const { return static_cast<uint8_t *>(ptr); }
  void *release() { return std::exchange(ptr, nullptr); }
  void reset(void *p) { rt.release(std::exchange(ptr, p), "USM buffer"); }
};

}  // namespace engine::ze
