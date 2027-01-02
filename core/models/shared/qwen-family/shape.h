// File dimensions and tensor checks for Qwen decoders. Each model supplies its own compiled limits.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "load/gguf.h"
#include "qwen-family/index_layout.h"

namespace engine::shared {
struct Group;
}

namespace engine::qwen_family {

enum class Projections { packed, separate };

struct Shape {
  Projections projections;
  uint32_t embd, layers;
  uint32_t context;        // the context the model was trained on; past it the rotation scales (rope_scaling.h)
  uint32_t hc, hc_lr;
  uint32_t gdn_kh, gdn_vh, gdn_d, gdn_inner, gdn_conv;
  uint32_t att_h, att_kv, att_key, att_value;
  uint32_t rot;
  float rope_base, eps;
  uint32_t idx_h, idx_d, idx_topk;
  uint32_t idx_block;      // the largest of attention.compress_ratios
  uint32_t attn_interval;
  uint32_t experts, used, ff, shared_ff;
  uint32_t vocab;  // output.weight's rows
  uint32_t ple_heads, ple_row, ple_dil;
  std::optional<uint32_t> ple_conv;  // when absent PLE uses the DeltaNet kernel length
  std::vector<int64_t> compress_ratios;  // one a layer
  std::vector<int64_t> rope_sections;    // rope.dimension_sections: time, height, width, and a fourth of 0

  uint32_t idx_padding;  // candidate pairs reserved beyond the whole blocks

  bool attn(uint32_t l) const { return (l + 1) % attn_interval == 0; }  // else a Gated DeltaNet layer
  uint32_t attn_layers() const { return layers / attn_interval; }
  uint32_t hc_dim() const { return hc * embd; }
  uint32_t kv_head_bytes() const { return att_key / 32 * Q8_BLOCK; }  // one head of one cell in the 8-bit KV cache
  uint32_t idx_key_bytes() const { return idx_d / 32 * Q8_BLOCK; }  // one indexer key of one cell, the same way
  uint32_t idx_cells() const { return idx_topk + idx_block - 1; }  // the most cells a row attends to
  uint32_t idx_blocks() const { return idx_topk / idx_block; }  // the whole blocks those cells hold
  uint32_t att_splits() const { return (idx_cells() + Q_ATT_SPLIT - 1) / Q_ATT_SPLIT; }  // attn_split's ATT_SPLITS
  uint32_t idx_capacity() const { return idx_blocks() + idx_padding; }
  uint32_t idx_cand() const { return 2 * idx_capacity() + 2; }  // pairs and the count with padding
  uint32_t ple_hist() const {
    const auto kernel = ple_conv.value_or(gdn_conv);
    return kernel ? ple_dil * (kernel - 1) : 0;
  }
};

struct KernelSizes {
  uint32_t embd, hc, hc_lr, gdn_d, gdn_conv;
  uint32_t att_h, att_kv, att_d, rot, idx_h, idx_d, idx_topk, idx_block;
  uint32_t used, ple_dil, ple_conv;
  float rope_base, eps;
  uint32_t sec_t, sec_h, sec_w;
};

using Metadata = std::map<std::string, GgufValue>;
using Tensors = std::map<std::string, GgufTensor>;

Shape read_dimensions(const Metadata &meta, const Tensors &tensors, Projections projections, uint32_t idx_padding);
std::vector<std::string> check_dimensions(const Shape &s, const Tensors &tensors, const KernelSizes &k);
// Each rank needs whole heads, vocabulary rows and down-projection blocks. With no groups, check equal cuts.
std::vector<std::string> check_split(const Shape &s, const Tensors &tensors, uint32_t cards,
                                     std::span<const shared::Group> groups = {});

}  // namespace engine::qwen_family
