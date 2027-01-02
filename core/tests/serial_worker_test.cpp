// One worker can serve successive jobs. Each completion owns the join, independent of the worker's lifetime.
#include <future>
#include <latch>
#include <memory>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <vector>

#include "test_util.h"
#include "util/serial.h"

int main() {
  engine::SerialWorker<int> worker;
  std::binary_semaphore release{0};
  int written = 0;
  auto first = worker.submit([&] {
    release.acquire();
    return ++written;
  });
  EXPECT(first.valid() && !first.ready(), "blocked job was ready");
  release.release();
  first = {};
  EXPECT(!first.valid() && written == 1, "replacing a job did not join it");

  auto error = worker.submit([]() -> int { throw std::runtime_error("job"); });
  try {
    error.get();
    EXPECT(false, "lost job error");
  } catch (const std::runtime_error &) {
  }
  EXPECT(!error.valid(), "failed result was not consumed");

  std::thread::id previous;
  for (int i = 0; i < 64; ++i) {
    auto job = worker.submit([&previous, n = std::make_unique<int>(i)] {
      if (!*n) previous = std::this_thread::get_id();
      return previous == std::this_thread::get_id() ? *n : -1;
    });
    auto moved = std::move(job);
    EXPECT(!job.valid() && moved.get() == i, "job %d ran on a different thread", i);
  }
  EXPECT(previous != std::this_thread::get_id(), "job ran on the submitter");

  engine::Completion<std::unique_ptr<int>> last;
  {
    engine::SerialWorker<std::unique_ptr<int>> temporary;
    last = temporary.submit([] { return std::make_unique<int>(7); });
  }
  EXPECT(last.ready() && *last.get() == 7, "worker did not finish its last job");

  // Concurrent callers can enqueue without waiting for the running job.
  {
    engine::SerialWorker<int> shared;
    std::binary_semaphore gate{0};
    auto blocked = shared.submit([&] {
      gate.acquire();
      return 1;
    });
    auto queued = shared.submit([] { return 2; });
    EXPECT(!blocked.ready() && !queued.ready(), "queued job ran before blocked job");
    gate.release();
    EXPECT(blocked.get() == 1 && queued.get() == 2, "FIFO order lost");
  }

  {
    engine::SerialWorker<int> raced;
    constexpr int threads = 4, jobs = 16;
    std::latch start{threads};
    std::vector<std::future<void>> callers;
    for (int t = 0; t < threads; ++t) {
      callers.push_back(std::async(std::launch::async, [&, t] {
        std::vector<engine::Completion<int>> pending;
        start.arrive_and_wait();
        for (int i = 0; i < jobs; ++i) {
          const int value = t * jobs + i;
          pending.push_back(raced.submit([value] { return value; }));
        }
        for (int i = 0; i < jobs; ++i) EXPECT(pending[i].get() == t * jobs + i, "concurrent submit mismatch");
      }));
    }
    for (auto &f : callers) f.get();
  }
  return 0;
}
