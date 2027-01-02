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
  uint32_t target_vocab = 0, target_layers = 0;  // optional exact target geometry

  uint32_t selector_rank = 0, selector_top_k = 0;

  uint32_t feat_dim() const { return layers * embd; }
  uint32_t kp_dim() const { return 2 * conv_kernel_size * (embd / conv_group_size); }
  uint32_t conv_base_elements() const { return 4 * embd; }
  uint32_t splits() const;
  uint32_t ring_len() const { return splits() * (head_dim / 2); }
  uint32_t tile_heads() const;
  void validate() const;
  void validate_cards(uint32_t cards) const;
};

struct DflashConfig {
  DflashShape shape{};
  int32_t mask_token = 0;
  bool is_causal = false;
  std::vector<uint32_t> target_layer_ids;
  std::string tap_mode;
};

// Reads published DFlash 2 model.safetensors tensors by byte range.
class DflashFile {
 public:
  explicit DflashFile(const std::string &dir, const DflashShape &expected);
  ~DflashFile() = default;
  DflashFile(const DflashFile &) = delete;
  DflashFile &operator=(const DflashFile &) = delete;

  // Read `elements` BF16 words for `name`. Only the last reader drops the range from the page cache.
  std::vector<uint16_t> tensor(const std::string &name, size_t elements, bool last = true) const;

 private:
  struct Fd {
    int fd = -1;
    explicit Fd(int f = -1) : fd(f) {}
    ~Fd();
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    Fd(Fd &&o) noexcept : fd(o.fd) { o.fd = -1; }
    Fd &operator=(Fd &&o) noexcept;
    int get() const { return fd; }
    explicit operator bool() const { return fd >= 0; }
  };
  struct Range {
    uint64_t begin, end;
    std::string dtype;
  };
  [[noreturn]] void fail(const std::string &what) const;

  std::string path_;
  Fd fd_;
  std::map<std::string, Range> ranges_;
};

enum class DraftDirKind { dflash, dflash_partial, dflash_legacy, mtp, none };

// Shared classification precedence: complete DFlash, retired split manifest, partial DFlash, MTP, absent.
DraftDirKind classify_draft_dir(const std::string &dir);

// True when `dir` holds published model.safetensors and config.json; throws on legacy split or partial DFlash dirs.
bool is_dflash_dir(const std::string &dir);

// Read the drafter geometry, taps and mask from config.json. The target checks its own readout contract.
DflashConfig read_dflash_config(const std::string &dir);

std::vector<uint16_t> read_dflash_tensor(const std::string &dir, const std::string &name, size_t elements,
                                         const DflashShape &expected);

// BF16 conversion and row/column sharding helpers for uploading drafter weights to cards.
std::vector<float> bf16_to_f32(const std::vector<uint16_t> &h);
std::vector<uint16_t> slice_rows(const std::vector<uint16_t> &w, size_t cols, size_t r0, size_t nrows);
std::vector<uint16_t> slice_cols(const std::vector<uint16_t> &w, size_t nrows, size_t cols, size_t k0, size_t n);
std::vector<uint16_t> concat_bf16(std::initializer_list<std::vector<uint16_t>> parts);

}  // namespace engine::shared
