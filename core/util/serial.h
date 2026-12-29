// One worker runs successive jobs. Callers can overlap their own work with a pending result.
#pragma once

#include <chrono>
#include <future>
#include <mutex>
#include <semaphore>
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
    if (thread_.joinable()) post({});
  }

  // Concurrent submissions wait for the previous job. The result can outlive the worker.
  Completion<T> submit(auto fn) {
    std::packaged_task<T()> task(std::move(fn));
    std::call_once(start_, [this] { thread_ = std::jthread([this] { run(); }); });
    Completion<T> result(task.get_future());
    post(std::move(task));
    return result;
  }

 private:
  void post(std::packaged_task<T()> task) {
    idle_.acquire();
    next_ = std::move(task);
    ready_.release();
  }

  void run() {
    for (;;) {
      ready_.acquire();
      if (!next_.valid()) return;
      next_();
      next_ = {};
      idle_.release();
    }
  }

  std::once_flag start_;
  std::binary_semaphore idle_{1}, ready_{0};
  std::packaged_task<T()> next_;
  std::jthread thread_;  // joins before either semaphore is destroyed
};

}  // namespace engine
