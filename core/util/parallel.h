// A fixed pool of worker threads that run a function over a range of indices, with the calling thread taking part.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace engine {

class Pool {
 public:
  // pin: each worker on a physical core of its own, the first CPU of each core the process may use from the second
  // core on, so no two workers share a core's execution units; unpinned when there are too few cores.
  explicit Pool(unsigned workers, bool pin = false);
  ~Pool();
  Pool(const Pool &) = delete;
  Pool &operator=(const Pool &) = delete;

  // Calls f(i) for every i in [0, n), spread over the workers and the caller.
  // On failure, stop taking work and rethrow on the caller after all active calls finish.
  void run(uint64_t n, const std::function<void(uint64_t)> &f);
  unsigned size() const { return (unsigned)threads_.size() + 1; }
  // How many times run has been called. For the thread that calls run, between runs.
  uint64_t runs_started() const { return runs_; }

 private:
  struct Job {
    const std::function<void(uint64_t)> &fn;
    uint64_t n;
    std::once_flag failed;
    std::exception_ptr error;
    alignas(64) std::atomic<uint64_t> next{0};
    alignas(64) std::atomic<unsigned> helpers{0};
  };
  void stop();
  void work(int cpu);
  static void drain(Job &job);

  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_;
  Job *job_ = nullptr;  // borrowed under mu_; a worker holds a helper count until it stops using the job
  std::atomic<uint64_t> runs_{0};
  uint64_t generation_ = 0;
  bool stop_ = false;
};

}  // namespace engine
