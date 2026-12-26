// The threads preparing an expert exchange and moving the previous exchange's experts into the arena.
#pragma once

#include <atomic>
#include <exception>
#include <thread>
#include <utility>

#include "api/model.h"

namespace engine::qwen_family {

class SwapWork {
 public:
  template <class F>
  void prepare(bool exchange, F work) {
    exchange_ = exchange;
    start(swap_, [this, work = std::move(work)]() mutable {
      try {
        work();
      } catch (...) {
        error_ = std::current_exception();
      }
    });
  }

  template <class F>
  void move(F work) {
    start(move_, std::move(work));
  }

  bool ready() const { return busy_.load() == 0; }

  // Read the worker's result only after ready() or join().
  bool failed() const { return error_ != nullptr; }

  // Only the engine thread sets exchange_: the worker may still be writing the plan.
  bool join_round(SwapMode mode, bool kv_short) {
    if (mode == SwapMode::adaptive && !kv_short && exchange_ && !ready()) return false;
    join();
    return true;
  }

  void join_moves() {
    if (move_.joinable()) move_.join();
  }

  // A failed direct read leaves incomplete pieces. No consumer may apply them.
  void join() {
    if (swap_.joinable()) swap_.join();
    join_moves();
    if (error_) std::rethrow_exception(error_);
  }

  // Sleep and close discard the plan, including any failed reads.
  void discard() {
    if (swap_.joinable()) swap_.join();
    join_moves();
    error_ = nullptr;
  }

 private:
  template <class F>
  void start(std::thread &thread, F work) {
    busy_++;
    try {
      thread = std::thread([this, work = std::move(work)]() mutable {
        work();
        busy_--;
      });
    } catch (...) {
      busy_--;
      throw;
    }
  }

  std::thread swap_, move_;
  std::atomic<int> busy_{0};
  std::exception_ptr error_;
  bool exchange_ = false;
};

}  // namespace engine::qwen_family
