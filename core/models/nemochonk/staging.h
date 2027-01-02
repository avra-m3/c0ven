// Prompt misses share the reader and the resident experts' GPU scratch.
#pragma once

#include <algorithm>
#include <array>
#include <exception>

#include "models/nemochonk/experts.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/moe.h"
#include "util/parallel.h"

namespace engine::nemochonk {

void measure_prefetch(MoeTimes &t, std::array<MissStats::Interval, 2> copies, MissStats::Interval compute);

template <class Upload, class Sync>
void copy_pair(Pool &pool, Upload upload, Sync sync) {
  // A failed append can leave copies in flight. Join both before releasing any GPU waits.
  std::exception_ptr errors[2];
  pool.run(2, [&](uint64_t c) noexcept {
    try {
      upload(c);
      sync(c);
    } catch (...) {
      errors[c] = std::current_exception();
      if (!ze::queue_stuck()) {
        try {
          sync(c);
        } catch (...) {
          ze::mark_stuck();
        }
      }
    }
  });
  for (const auto &error : errors)
    if (error) std::rethrow_exception(error);
}

struct StageBuffers {
  // memory.py reserves one top-k of packed weights per card, shared by both halves.
  static constexpr uint32_t slots = Router::used, half = slots / 2;
  static_assert(slots == 2 * half);
  static constexpr bool fits(uint32_t host, uint32_t disk) { return !disk && host <= slots; }
  static constexpr size_t disk_limit(size_t slots) { return std::max<size_t>(1, std::min<size_t>(half, slots / 2)); }
  static constexpr uint32_t batches(size_t slots) {
    // Disk batches are no larger than host batches. One host expert and the
    // rest on disk attain the worst case because the tiers round up separately.
    const auto limit = disk_limit(slots);
    return 1 + (Router::experts - 1 + limit - 1) / limit;
  }
  static constexpr size_t bytes = slots * Experts::slot_bytes;
  uint8_t *weights;
  ExpertPartition parts;
  uint64_t *ticks;  // host, three per batch: before wait, after wait, after products
  ze::EventPool events;
  ze::List copy;

  void after_copy(ze::List &list, uint32_t i, bool timed, auto products) {
    auto *ts = ticks + 3 * i;
    if (timed) list.timestamp(ts);
    list.wait({events[2 * i]});
    if (timed) {
      list.timestamp(ts + 1);
      list.barrier();
    }
    products();
    if (timed) {
      list.barrier();
      list.timestamp(ts + 2);
      list.barrier();
    }
  }

  StageBuffers(ze::Runtime &rt, uint32_t card, uint8_t *device, uint64_t *host, uint32_t batches, ExpertPartition layout)
      : weights(device), parts(layout), ticks(host), events(rt, 2 * batches), copy(rt, card, ze::List::immediate, true) {}
};

class Staging {
 public:
  // Start the first disk batch before the input projection. Keep the layer stable until run returns.
  Staging(StageBuffers &buffers, DiskBacking &backing, std::span<const ResidentExpert> layer,
          std::span<const MissJob> jobs, MoeTimes &times, bool timed, StageBuffers *second = nullptr);
  void record(ze::List &list, Experts &gpu, uint32_t rows, const uint16_t *input, float *output,
              size_t first_job, uint32_t index = 0);
  // Execute the closed lists and feed their staged products. Device timings use the first card.
  void run(ze::List &list, const ze::Card &card, ze::List *second = nullptr, const ze::EventPool *events = nullptr);

 private:
  struct Batch {
    std::vector<const ResidentExpert *> experts;
    std::vector<Experts::Job> jobs;
  };
  StageBuffers *buffers[2];
  uint32_t cards;
  DiskBacking &backing;
  MoeTimes &t;
  bool timed;
  std::vector<Batch> batches;
  Completion<DiskBacking::Batch> reads;
  void prefetch(size_t index);
  uint8_t *slot(uint32_t index, size_t i) const {
    return buffers[index]->weights + (i % 2) * StageBuffers::half * buffers[index]->parts.bytes(index);
  }
  void upload(size_t batch, size_t pos, const DiskBacking::Lease *lease = nullptr);
};

}  // namespace engine::nemochonk
