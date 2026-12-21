// Routed experts in a resident cache or a prompt staging half.
#pragma once

#include <memory>
#include <span>

#include "quant.h"
#include "ze/library.h"

namespace engine::nemochonk {

class Experts {
 public:
  static constexpr uint32_t hidden = 4096;
  static constexpr uint64_t slot_bytes = 2ull * 768 * hidden * (quant_block_values(QT_MXFP4) / 2 + 1) /
                                         quant_block_values(QT_MXFP4);
  struct Job {
    uint32_t row, expert, slot, rank;
  };

  // rt and lib outlive the scratch. Allow one outstanding list per instance.
  // Split slots pack half the W1 rows and matching W2 columns. Sum the two FP32 outputs per rank.
  Experts(ze::Runtime &rt, ze::Library &lib, uint32_t card, uint32_t max_rows, bool split = false);
  ~Experts();

  // cache starts at packed slot zero. Jobs in any order name distinct (row,rank) pairs.
  // BF16 input [rows,768], FP32 output [rows,10,768]. Unassigned ranks stay untouched.
  // Jobs are copied here. first_job reserves their host metadata after earlier batches
  // on the same ordered list. Keep the buffers alive through execution and the weights
  // stable during their products. Set decode for A8 groups; prompt and draft use FP16 tiles.
  void record(ze::List &list, const uint8_t *cache, uint32_t rows, std::span<const Job> jobs,
              const uint16_t *input, float *output, bool decode, size_t first_job = 0);

  // Device-selected IDs. slots maps each ID to a cache slot or UINT32_MAX.
  void record_decode(ze::List &list, const uint8_t *cache, uint32_t rows, const uint32_t *slots, const int32_t *ids,
                     const uint16_t *input, float *output, uint8_t *mask, uint32_t *request);

  // All draft ranks are resident. Use the FP16 prompt products with device-selected assignments.
  void record_draft(ze::List &list, const uint8_t *cache, uint32_t rows, const uint32_t *slots, const int32_t *ids,
                    const uint16_t *input, float *output, uint8_t *mask);

 private:
  struct Scratch;
  std::unique_ptr<Scratch> scratch_;
};

}  // namespace engine::nemochonk
