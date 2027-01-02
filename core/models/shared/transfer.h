// Lifetime barrier for a batch of immediate transfers.
#pragma once

#include <cstddef>
#include <exception>

namespace engine::shared {

// A submission may fail after an earlier rank started reading its source. Keep that source
// alive through every wait. The wait hook owns the driver's stuck-queue policy.
void transfer_all(size_t ranks, auto submit, auto wait) {
  std::exception_ptr error;
  try {
    submit();
  } catch (...) {
    error = std::current_exception();
  }
  for (size_t i = 0; i < ranks; ++i) {
    try {
      wait(i);
    } catch (...) {
      if (!error) error = std::current_exception();
    }
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace engine::shared
