// Host side of kernels/include/doorbell.h. Step storage is reused only after the list fences.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <stdexcept>
#include <string>

namespace engine::cpu {

inline void await_request(uint32_t &word, uint32_t step, uint32_t layer) {
  std::atomic_ref<uint32_t> seq(word);
  auto t0 = std::chrono::steady_clock::now();
  for (uint32_t k = 0; seq.load(std::memory_order_acquire) != step; k++) {
    _mm_pause();
    if ((k & 0xffff) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10))
      throw std::runtime_error("card 0 did not publish layer " + std::to_string(layer) + "'s experts");
  }
}

inline void publish_answer(uint32_t &word, uint32_t step) {
  std::atomic_ref<uint32_t>(word).store(step, std::memory_order_release);
}

}  // namespace engine::cpu
