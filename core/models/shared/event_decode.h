// Host-event handoff between GPU decode lists and CPU work (staged KV claims and routed expert misses).
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace engine::model_ops {

// Each stage has GPU-to-host ready event(s) followed by one host-to-GPU done event.
// A KV page claim needs one ready event per rank in the group; routed experts publish only on rank zero.
// The list that reuses resident pages omits KV stages but keeps the same expert event IDs.
class EventDecodeSchedule {
 public:
  struct Stage {
    uint32_t layer, ready, done;
    bool kv;
  };

  void add(uint32_t layer, bool kv, bool experts, uint32_t kv_ranks = 1) {
    if (kv) {
      const uint32_t r = size();
      all_.push_back({layer, r, r + kv_ranks, true});
    }
    if (experts) {
      const uint32_t r = size();
      all_.push_back({layer, r, r + 1, false});
      experts_.push_back(all_.back());
    }
  }

  uint32_t size() const { return all_.empty() ? 0 : all_.back().done + 1; }

  std::span<const Stage> group(bool claim, uint32_t first, uint32_t end) const {
    const auto &stages = claim ? all_ : experts_;
    auto before = [](Stage s, uint32_t layer) { return s.layer < layer; };
    auto it = std::lower_bound(stages.begin(), stages.end(), first, before);
    return {it, std::lower_bound(it, stages.end(), end, before)};
  }

 private:
  std::vector<Stage> all_, experts_;
};

constexpr uint32_t router_ready(uint32_t mi) { return 2 * mi; }
constexpr uint32_t miss_done(uint32_t mi) { return 2 * mi + 1; }

// Submit one group once per card. Each stage waits for the GPU's ready event(s), runs host work, and signals done.
// On failure after full submission, releases every outstanding host wait (including n-gram) and drains all cards.
template <class Execute, class Drain, class Gather, class SignalNgram, class Wait, class Compute, class SignalStage,
          class IsStuck, class MarkStuck>
void run_event_decode(uint32_t ncards, uint32_t first, uint32_t end, Execute execute, Drain drain, Gather gather,
                      SignalNgram signal_ngram, Wait wait, Compute compute, SignalStage signal_stage,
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
      signal_stage(mi);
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
      for (; mi < end; mi++) signal_stage(mi);
      finish();
    } catch (...) {
      mark_stuck();
    }
    throw;
  }
}

}  // namespace engine::model_ops
