// A failed task must not outlive the borrowed callback or lose a worker.
#include <atomic>
#include <barrier>
#include <stdexcept>
#include <thread>

#include "test_util.h"
#include "util/parallel.h"

int main() {
  engine::Pool pool(1);
  const auto caller = std::this_thread::get_id();
  for (bool on_caller : {true, false}) {
    std::barrier start(2);
    std::atomic<bool> finished{false};
    try {
      pool.run(2, [&](uint64_t) {
        start.arrive_and_wait();
        if ((std::this_thread::get_id() == caller) == on_caller) throw std::runtime_error("task");
        finished = true;
      });
      EXPECT(false, "missing task exception");
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()) == "task" && finished, "wrong error or callback still active");
    }
  }
  std::atomic<unsigned> count{0};
  uint32_t expected = 0;
  for (uint32_t i = 0; i < 1000; ++i) {
    pool.run(i % 17, [&](uint64_t) { ++count; });
    expected += i % 17;
    EXPECT(count == expected, "incorrect task count at run %u", i);
  }
  EXPECT(pool.runs_started() == 1002, "run count excludes short or failed jobs");
}
