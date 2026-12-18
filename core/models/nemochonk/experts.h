// Resident routed experts. A batch contains only the assignments whose weights are on this card.
#pragma once

#include <memory>
#include <span>

#include "ze/library.h"

namespace engine::nemochonk {

class Experts {
 public:
  struct Job {
    uint32_t row, expert, slot, rank;
  };

  // rt and lib outlive the scratch. Allow one outstanding batch per instance.
  Experts(ze::Runtime &rt, ze::Library &lib, uint32_t card, uint32_t max_rows);
  ~Experts();

  // cache starts at packed slot zero. Jobs in any order name distinct (row,rank) pairs.
  // BF16 input [rows,768], FP32 output [rows,10,768]. Unassigned ranks stay untouched.
  // Jobs are copied here. Keep cache, input, output and this instance alive and unchanged
  // through execution, including any replays. Decode uses A8; prompt uses FP16 tiles.
  void record(ze::List &list, const uint8_t *cache, uint32_t rows, std::span<const Job> jobs,
              const uint16_t *input, float *output, bool decode);

 private:
  struct Scratch;
  std::unique_ptr<Scratch> scratch_;
};

}  // namespace engine::nemochonk
