// One worker runs successive jobs. Callers can overlap their own work with a pending result.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <utility>

namespace engine {

// get() reports the job's exception. Discarding or replacing a result still joins the job so its
// caller can reclaim borrowed buffers, even on an error path.
template <class T>
class Completion {
 public:
  Completion() = default;
  explicit Completion(std::future<T> result) : result_(std::move(result)) {}
  Completion(Completion &&) = default;
  Completion &operator=(Completion other) noexcept {
    std::swap(result_, other.result_);
    return *this;
  }
  ~Completion() {
    if (valid()) {
      // Take the value: the worker may still hold its end of the shared state, including any leases.
      try {
        result_.get();
      } catch (...) {
      }
    }
  }

  bool valid() const { return result_.valid(); }
  bool ready() const { return valid() && result_.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }
  T get() { return result_.get(); }

 private:
  std::future<T> result_;
};

template <class T>
class SerialWorker {
 public:
  ~SerialWorker() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    cv_.notify_one();
  }

  // Concurrent submissions run in FIFO order without blocking the caller. The result can outlive the worker.
  Completion<T> submit(auto fn) {
    std::packaged_task<T()> task(std::move(fn));
    auto future = task.get_future();
    {
      std::lock_guard lock(mu_);
      if (!thread_.joinable()) thread_ = std::jthread([this] { run(); });
      queue_.push_back(std::move(task));
    }
    cv_.notify_one();
    return Completion<T>(std::move(future));
  }

 private:
  void run() {
    for (;;) {
      std::packaged_task<T()> task;
      {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      task();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::packaged_task<T()>> queue_;
  bool stop_ = false;
  std::jthread thread_;  // joins before mutex, condition variable or queue are destroyed
};

}  // namespace engine
