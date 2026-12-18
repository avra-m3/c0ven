// Host-event handoff between rank zero's router and CPU experts.
#pragma once

#include <cstdint>

namespace engine::model_ops {

constexpr uint32_t router_ready(uint32_t mi) { return 2 * mi; }
constexpr uint32_t miss_done(uint32_t mi) { return 2 * mi + 1; }

// Submit one group. Only rank zero publishes jobs. Its list waits for the host even when a layer has no misses.
template <class Execute, class Drain, class Gather, class SignalNgram, class Wait, class Compute, class SignalMiss,
          class IsStuck, class MarkStuck>
void run_event_decode(uint32_t ncards, uint32_t first, uint32_t end, Execute execute, Drain drain, Gather gather,
                      SignalNgram signal_ngram, Wait wait, Compute compute, SignalMiss signal_miss,
                      IsStuck is_stuck, MarkStuck mark_stuck) {
  uint32_t submitted = 0, mi = first;
  bool ngram_done = false;
  auto finish = [&] {
    for (uint32_t c = 0; c < ncards; c++) drain(c);
  };
  try {
    for (uint32_t c = ncards; c-- > 0;) {
      execute(c);
      submitted++;
    }
    gather();
    signal_ngram();
    ngram_done = true;
    for (; mi < end; mi++) {
      wait(mi);
      compute(mi);
      signal_miss(mi);
    }
    finish();
  } catch (...) {
    if (!submitted || is_stuck()) throw;
    if (submitted != ncards) {
      // A peer wait on a missing list cannot be released by the host.
      mark_stuck();
      throw;
    }
    try {
      if (!ngram_done) signal_ngram();
      for (; mi < end; mi++) signal_miss(mi);
      finish();
    } catch (...) {
      mark_stuck();
    }
    throw;
  }
}

}  // namespace engine::model_ops
