// The CPU's share of the routed experts: the misses, computed whole with ggml's CPU kernels on the weights in
// the file's layout (docs/DESIGN.md, section 9, "The CPU side"; ADR-0004), or native MXFP4 with A8. The activation is
// first converted to each weight type's dot-product type (docs/spec/MODEL_LAYER.md, section 6).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cpu/multirow.h"
#include "util/parallel.h"

struct ggml_type_traits_cpu;

namespace engine {

// One expert's three matrices in the file's layout: gate and up are rows x K, down is K_out x rows. With down_parts
// of 2, down is two regions, the first part of every row's blocks and then the second (a card stages only its own for
// a prompt). down_blocks zero means equal parts, and the CPU adds one dot per part. Otherwise it holds each part's
// width in blocks, summing to a whole row, and the CPU dots each row joined again, with the bits of the file's row.
struct ExpertWeights {
  const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
  uint32_t down_parts = 1;
  uint16_t down_blocks[2] = {0, 0};
  // MXFP4: gate and down are W1 and W2 codes. The two scale planes may be disjoint disk spans.
  const uint8_t *gate_scales = nullptr, *down_scales = nullptr;
  bool row_major_down = false;  // disk leases keep rank slices adjacent in each row; dot order stays the same
  bool operator==(const ExpertWeights &) const = default;
  size_t down_index(uint32_t r, uint32_t rank, uint32_t rows) const {
    return row_major_down ? size_t(r) * down_parts + rank : size_t(rank) * rows + r;
  }
};

struct ExpertShape {
  uint32_t gate_type = 0, down_type = 0;
  uint32_t n_embd = 0;  // K of gate and up, rows of down
  uint32_t n_ff = 0;    // rows of gate and up, K of down
  // Above 0, the SwiGLU limit L: before the SiLU, gate becomes min(gate, L) and up clamp(up, -L, L)
  // (docs/spec/MODEL_LAYER.md, section 4.3). 0 leaves both as they are.
  float swiglu_limit = 0.0f;
};

enum class ExpertActivation { swiglu, softcapped_relu2 };
enum class ExpertPlanes { gate_up_down, codes_and_scales };
enum class ExpertOutput { weighted_sum, rank_scatter };

// Input, accumulation and output are FP32. Each projection quantizes its input to its dot type.
struct ExpertProduct {
  uint32_t inputs, hidden, outputs;
  ExpertActivation activation;
  float limit;  // SwiGLU clamp (zero disables it), or the soft cap before squared ReLU
  ExpertPlanes planes;
  uint32_t gate_type, down_type;
  ExpertOutput output;

  static ExpertProduct swiglu(const ExpertShape &shape);
  static ExpertProduct relu2(uint32_t width, uint32_t hidden, ExpertOutput output);
};

struct ExpertBytes {
  size_t gate, up, down, gate_scales, down_scales;
  // Both matrices contain width * hidden values, with one scale per complete block of 32.
  static constexpr ExpertBytes mxfp4(uint32_t width, uint32_t hidden) {
    const size_t n = size_t(width) * hidden;
    return {n / 2, 0, n / 2, n / 32, n / 32};
  }
};

// Bind before submitting work. Unsupported combinations or incomplete blocks throw invalid_argument.
class CpuProduct {
 public:
  explicit CpuProduct(ExpertProduct product);
  const ExpertProduct &spec() const { return spec_; }
  const ExpertBytes &bytes() const { return bytes_; }
  void validate(const ExpertWeights &weights) const;

 private:
  friend class CpuExperts;
  ExpertProduct spec_;
  ExpertBytes bytes_{};
  const ggml_type_traits_cpu *gate_ = nullptr, *down_ = nullptr, *xq_ = nullptr, *hq_ = nullptr;
  DotRows gate_rows_ = nullptr, down_rows_ = nullptr;
  size_t gate_row_, down_row_, down_block_, x_bytes_, h_bytes_, h_block_bytes_;
  uint32_t down_blocks_, h_block_, h_rows_;
};

class CpuExperts {
 public:
  explicit CpuExperts(Pool &pool);

  // y = sum over k of w[k] * down_k(silu(gate_k x) * (up_k x)), the experts taken in order, gate_k x and up_k x
  // clamped first when shape.swiglu_limit is above 0.
  // For two QT_MXFP4 matrices W1 takes softcapped squared ReLU. All planes are borrowed until return.
  void compute(const ExpertShape &shape, const std::vector<ExpertWeights> &experts, const std::vector<float> &w,
               const float *x, float *y);

  // The same for several tokens at once: token t's experts are the jobs with tok == t, summed in the order given.
  // An expert several tokens need is one job per token, but its weights are read once for all of them.
  struct Job {
    ExpertWeights expert;
    uint32_t tok = 0;
    float w = 0;
  };
  // For MXFP4, an optional distinct output row per job scatters unweighted products. The caller
  // supplies space through the largest row index. Other rows are untouched.
  // Returns the number of distinct experts across all the tokens.
  uint32_t compute_many(const ExpertShape &shape, const std::vector<Job> &jobs, uint32_t ntok, const float *x,
                        uint64_t x_stride, float *y, uint64_t y_stride, std::span<const size_t> scatter = {});
  // Bound form. Strides count floats. Supply one distinct destination per job for rank_scatter,
  // otherwise none. The weights and buffers are borrowed until the worker pool returns.
  uint32_t compute_many(const CpuProduct &product, const std::vector<Job> &jobs, uint32_t ntok, const float *x,
                        uint64_t x_stride, float *y, uint64_t y_stride, std::span<const size_t> scatter = {},
                        bool reuse_x = false);

  // The rows of h compute_many makes at a time in its one pool job: 32, or one block of the down's dot-product type
  // when that is longer. 0 when n_ff is not a multiple of them; compute_many then runs three pool jobs, which is slower.
  static uint32_t h_rows(const ExpertShape &shape);

 private:
  Pool &pool_;
  std::vector<uint8_t> xq_, hq_;
  std::vector<float> g_, u_, out_, hf_;
  std::vector<uint8_t> xqm_;
};

}  // namespace engine
