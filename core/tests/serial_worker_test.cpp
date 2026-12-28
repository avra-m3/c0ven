// One worker can serve successive jobs. Each completion owns the join, independent of the worker's lifetime.
#include <memory>
#include <semaphore>
#include <stdexcept>
#include <thread>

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
  return 0;
}
