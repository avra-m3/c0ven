// Paired regular lists. A round owns two sender events until both lists finish.
#pragma once

#include <functional>
#include <stdexcept>
#include <vector>

#include "cpu/doorbell.h"
#include "models/nemochonk/submission.h"
#include "ze/library.h"

namespace engine::nemochonk {

// Decode only. Each card uses its own clock. Read ticks after both fences complete.
struct PairProfile {
  static constexpr size_t capacity = 2048;
  inline static thread_local PairProfile *active = nullptr;
  explicit PairProfile(uint64_t *storage) : ticks(storage) {
    exchanges.reserve(162);
    active = this;
  }
  ~PairProfile() { active = nullptr; }
  uint64_t *ticks;
  size_t used = 0;
  bool moe = false;
  double merge_ms = 0;
  struct Lane {
    uint64_t other = 0, routed = 0, send = 0, peer = 0;
    double expert_ms = 0, join_ms = 0;
  } lanes[2];
  struct Transfer {
    uint32_t card;
    uint64_t *ticks;
  };
  std::vector<Transfer> exchanges;
  uint64_t *reserve(size_t count) {
    if (used + count > capacity) throw std::runtime_error("Nano pair trace overflow");
    used += count;
    return ticks + used - count;
  }
};

class Pair {
  ze::Library &lib_;
  ze::EventPool events_;
  ze::List first_, second_;
  uint64_t *span_[2]{};
  uint64_t mask_[2];
  std::vector<std::function<void()>> deferred_;
  std::vector<uint32_t *> answers_;
  const uint32_t *counts_ = nullptr;
  uint32_t rows_ = 0;
  uint32_t splits_ = 0;
  bool service_pending_ = false;

 public:
  Pair(ze::Runtime &rt, ze::Library &lib, uint32_t rounds)
      : lib_(lib), events_(rt, 2 * rounds), first_(rt, 0, ze::List::regular, false, false),
        second_(rt, 1, ze::List::regular, false, false),
        mask_{rt.cards()[0].timestamp_mask, rt.cards()[1].timestamp_mask} {}

  ze::List &list(uint32_t c) { return c ? second_ : first_; }
  bool peer_access() const { return lib_.peer_access(); }
  ze::EventPool &events() { return events_; }
  // Diagnostic readbacks borrow their destination until the paired fences complete.
  void after(std::function<void()> f) { deferred_.push_back(std::move(f)); }
  // Replays use the same host doorbells until the next recording.
  void await_answer(uint32_t &word) { answers_.push_back(&word); }
  // Cached lists bake the row count into their launches but borrow a shared live count.
  void decode_rows(uint32_t *counts, uint32_t rows) {
    if (counts_ && (counts_ != counts || rows_ != rows)) throw std::invalid_argument("mixed Nano decode rows");
    counts_ = counts;
    *counts = rows_ = rows;
  }
  void split_layer(uint32_t index) {
    if (index != splits_) throw std::invalid_argument("out-of-order Nano decode split");
    ++splits_;
  }
  void take_splits(uint32_t layers) {
    if (!service_pending_ || splits_ != layers) throw std::logic_error("incomplete Nano split decode");
    service_pending_ = false;
  }
  void begin() {
    counts_ = nullptr;
    splits_ = 0;
    service_pending_ = false;
    answers_.clear();
    deferred_.clear();
    first_.reset_list();
    second_.reset_list();
    if (auto *p = PairProfile::active) {
      for (unsigned c = 0; c < 2; ++c) {
        span_[c] = p->reserve(2);
        list(c).timestamp(span_[c]);
        list(c).barrier();
      }
    }
  }
  void close() {
    if (PairProfile::active)
      for (unsigned c = 0; c < 2; ++c) list(c).timestamp(span_[c] + 1);
    first_.close();
    second_.close();
  }
  void submit() {
    close();
    replay_submit();
  }
  void replay_submit() {
    if (counts_ && *counts_ != rows_) throw std::invalid_argument("Nano replay row count mismatch");
    if (splits_) {
      // The shared split runner submits and drains every part inside Moe::service.
      for (uint32_t i = 0; i < events_.size(); ++i) ZE_CHECK(zeEventHostReset(events_[i]));
      service_pending_ = true;
      return;
    }
    submit_lists(&events_, 2, [&](uint32_t c) -> ze::List & { return list(c); }, [] {}, [&](uint32_t) {
      for (auto *word : answers_) cpu::publish_answer(*word, 1);
      return true;
    });
  }
  void wait() {
    if (service_pending_) throw std::logic_error("Nano split decode needs host service");
    if (!splits_) drain_lists(2, [&](uint32_t c) -> ze::List & { return list(c); });
    for (auto &f : deferred_) f();
    deferred_.clear();
    if (auto *p = PairProfile::active) {
      for (unsigned c = 0; c < 2; ++c) {
        auto &lane = p->lanes[c];
        auto *s = span_[c];
        (p->moe ? lane.routed : lane.other) += (s[1] - s[0]) & mask_[c];
      }
    }
  }
  void run() {
    submit();
    wait();
  }
  // Without peer access the receiver lends pinned host memory, never its device buffer.
  void exchange(uint32_t c, uint32_t round, void *peer_dst, const void *src, size_t bytes) {
    ze::Exchange transfer{list(c), &events_, round * 2};
    auto *p = PairProfile::active;
    auto *ts = p ? p->reserve(3) : nullptr;
    if (ts) {
      list(c).timestamp(ts);
      list(c).barrier();
    }
    transfer.send(peer_dst, src, bytes);
    if (ts) {
      list(c).timestamp(ts + 1);
      list(c).barrier();
    }
    transfer.wait_peer();
    if (ts) {
      list(c).timestamp(ts + 2);
      list(c).barrier();
      p->exchanges.push_back({c, ts});
    }
  }
  void reduce(uint32_t c, uint32_t round, float *local, float *remote, float *peer_remote, uint16_t *out,
              uint32_t elements) {
    exchange(c, round, peer_remote, local, elements * sizeof(float));
    if ((elements & 255u) == 0)
      list(c).launch(lib_.get(c, "common_r8", "sum_pair_bf16_v4"), {c ? remote : local, c ? local : remote, out},
                     elements / 256, 1, 1, 64);
    else
      list(c).launch(lib_.get(c, "common_r8", "sum_pair_bf16"), {c ? remote : local, c ? local : remote, out},
                     elements / 64, 1, 1, 64);
  }
  void reduce_y2(uint32_t c, uint32_t round, const float *local, const float *remote, uint16_t *out,
                 uint32_t elements) {
    if (!peer_access()) throw std::logic_error("direct Nano reduction needs peer access");
    ze::Exchange transfer{list(c), &events_, round * 2};
    list(c).barrier();
    list(c).signal(transfer.signal());
    transfer.wait_peer();
    if ((elements & 255u) == 0)
      list(c).launch(lib_.get(c, "common_r8", "sum_pair_bf16_v4"), {c ? remote : local, c ? local : remote, out},
                     elements / 256, 1, 1, 64);
    else
      list(c).launch(lib_.get(c, "common_r8", "sum_pair_bf16"), {c ? remote : local, c ? local : remote, out},
                     elements / 64, 1, 1, 64);
  }
};

}  // namespace engine::nemochonk
