// Bound background checkpoint reads while other workers pack resident experts (ADR-0109).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>

#include "load/backing.h"
#include "load/direct.h"

namespace engine::shared {

struct SwapReads {
  enum class Mode { background, blocking };
  static constexpr unsigned workers = 4;

  DirectReader::ReadPool &pool;
  DiskBacking &staging;  // exclusive promotion slots, separate from foreground misses
  const ReadPriority &priority;

  // One batch at a time. A read owns its lease through store. Independent pack jobs
  // can run while readers yield. The pool joins all jobs before propagating a failure.
  void run(Mode mode, size_t count, auto spans, auto store, size_t jobs, auto pack) const {
    const size_t limit = mode == Mode::blocking ? pool.size() : pool.size() / 2;
    const size_t lanes = std::min({count, staging.capacity(), std::max<size_t>(1, limit)});
    std::atomic<size_t> next{0};
    pool.run(lanes + jobs, [&](size_t i) {
      if (i >= lanes) return pack(i - lanes);
      for (size_t j; (j = next++) < count;)
        store(j, staging.acquire(spans(j), &priority));
    });
  }
};

}  // namespace engine::shared
