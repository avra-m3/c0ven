// Prompt misses share the reader and the resident experts' GPU scratch.
#pragma once

#include "models/nemochonk/experts.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/moe.h"

namespace engine::nemochonk {

struct StageBuffers {
  static constexpr uint32_t half = 5, batches = (Router::experts + half - 1) / half;
  static constexpr size_t bytes = 2 * half * Experts::slot_bytes;
  uint8_t *weights;
  uint64_t *ticks;  // host, three per batch: before wait, after wait, after products
  ze::EventPool events;
  ze::List copy;

  StageBuffers(ze::Runtime &rt, uint32_t card, uint8_t *device, uint64_t *host)
      : weights(device), ticks(host), events(rt, 2 * batches), copy(rt, card, ze::List::immediate, true) {}
};

class Staging {
 public:
  // Start the first disk batch before the input projection. Keep the layer stable until run returns.
  Staging(StageBuffers &buffers, DiskBacking &backing, std::span<const ResidentExpert> layer,
          std::span<const MissJob> jobs, MoeTimes &times);
  void record(ze::List &list, Experts &gpu, uint32_t rows, const uint16_t *input, float *output, size_t first_job);
  // Execute the closed list and feed its staged products. Drain the list even on read errors.
  void run(ze::List &list, const ze::Card &card);

 private:
  struct Batch {
    std::vector<const ResidentExpert *> experts;
    std::vector<Experts::Job> jobs;
  };
  StageBuffers &b;
  DiskBacking &backing;
  MoeTimes &t;
  std::vector<Batch> batches;
  std::future<DiskBacking::Batch> reads;
  void prefetch(size_t index);
  uint8_t *slot(size_t i) const { return b.weights + (i % 2) * b.half * Experts::slot_bytes; }
};

}  // namespace engine::nemochonk
