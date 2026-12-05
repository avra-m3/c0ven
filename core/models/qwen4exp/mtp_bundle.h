// Views of one GGUF prediction block in the order consumed by the existing MTP kernels.
#pragma once

#include <array>

#include "load/gguf.h"

namespace engine::qwen4exp {

struct MtpGeometry {
  uint32_t layers, nextn, embd, hc, hc_lr, ff, att_h, att_kv, att_key;
};

class MtpBundle {
 public:
  MtpBundle(const MtpGeometry &shape, const std::map<std::string, GgufTensor> &tensors);
  uint32_t experts;
  std::vector<float> values(const std::string &name, size_t elements) const;
  std::vector<uint16_t> bf16(const std::string &name, size_t elements) const;

  void check_split(uint32_t cards) const;
  // The card's rows of gate/up and columns of down, packed into the same IQ4_NL slots as the BF16 drafter.
  void pack_expert(uint32_t expert, uint32_t card, uint32_t cards, uint8_t *gate, uint8_t *up, uint8_t *down) const;
  void release_experts(const GgufModel &model, uint32_t first, uint32_t count) const;

 private:
  struct View {
    const GgufTensor *t;
    uint32_t row, col, rows, cols;
    void read(uint64_t first_row, uint32_t nrows, uint32_t first_col, uint32_t ncols, float *out) const;
  };
  const View &view(const std::string &name, size_t elements) const;
  std::map<std::string, View> dense_;
  std::array<View, 3> routed_{};
};

}  // namespace engine::qwen4exp
