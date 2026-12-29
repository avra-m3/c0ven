// Completion of an immediate copy list that still borrows expert storage.
#pragma once

#include <stdexcept>

#include "ze/ze.h"

namespace engine::shared {

inline void wait_expert_copy(ze::List &list) {
  if (ze::queue_stuck()) throw std::runtime_error("stuck queue during expert transfer");
  try {
    list.synchronize();
  } catch (...) {
    // The lifetime of the DMA sources is now unknown.
    ze::mark_stuck();
    throw;
  }
}

}  // namespace engine::shared
