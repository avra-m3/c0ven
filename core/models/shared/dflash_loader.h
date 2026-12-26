// Shared DFlash 2 safetensors reader, config.json validator and BF16 weight slicing (ADR-0067, ADR-0107).
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace engine::shared {

inline constexpr const char *kDflashWeightsFile = "model.safetensors";
inline constexpr const char *kDflashConfigFile = "config.json";

struct DflashShape {
  uint32_t layers;
  uint32_t embd;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t ff;
  uint32_t conv_group_size;
  uint32_t conv_kernel_size;
  uint32_t sliding_window;
  float rope_base;
  uint32_t block_size;
  float rms_norm_eps;
};

struct DflashConfig {
  uint32_t embd = 0;
  uint32_t heads = 0;
  uint32_t kv_heads = 0;
  uint32_t ff = 0;
  float rope_base = 0.0f;
  int32_t mask_token = 0;
  bool is_causal = false;
  std::vector<uint32_t> target_layer_ids;
};

// Reads published DFlash 2 model.safetensors tensors by byte range without loading unused candidate-selector weights.
class DflashFile {
 public:
  explicit DflashFile(const std::string &dir, const DflashShape *check_projections = nullptr);
  ~DflashFile();
  DflashFile(const DflashFile &) = delete;
  DflashFile &operator=(const DflashFile &) = delete;

  // Read `elements` BF16 words for `name` and advise the OS to drop page-cache pages after reading.
  std::vector<uint16_t> tensor(const std::string &name, size_t elements) const;

 private:
  struct Range {
    uint64_t begin, end;
    std::string dtype;
  };
  [[noreturn]] void fail(const std::string &what) const;

  std::string path_;
  int fd_ = -1;
  std::map<std::string, Range> ranges_;
};

// True when `dir` holds published model.safetensors and config.json; throws on legacy split manifests.
bool is_dflash_dir(const std::string &dir);

// Validate config.json against the compiled drafter geometry and return parsed runtime values.
DflashConfig read_dflash_config(const std::string &dir, const DflashShape &expected);

std::vector<uint16_t> read_dflash_tensor(const std::string &dir, const std::string &name, size_t elements,
                                         const DflashShape *check_projections = nullptr);

// BF16 conversion and row/column sharding helpers for uploading drafter weights to cards.
std::vector<float> bf16_to_f32(const std::vector<uint16_t> &h);
std::vector<uint16_t> slice_rows(const std::vector<uint16_t> &w, size_t cols, size_t r0, size_t nrows);
std::vector<uint16_t> slice_cols(const std::vector<uint16_t> &w, size_t nrows, size_t cols, size_t k0, size_t n);
std::vector<uint16_t> concat_bf16(std::initializer_list<std::vector<uint16_t>> parts);

}  // namespace engine::shared
