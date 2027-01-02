// The MTP layer's execution layout, from either a raw BF16 directory or a GGUF NextN block. It borrows
// the target's embedding, final residual, output head and decode scratch; its routed experts and kernel module are its
// own.
#pragma once

#include <optional>

#include "models/shared/qwen-family/shape.h"
#include "quant.h"

namespace engine::qwen_family {

struct MtpSplit {
  uint32_t nq, nkv, ff;
  uint64_t up_off, down_off, slot_bytes, kv_cell_bytes;  // one K or V cell on this card
};

struct MtpShape {
  struct {
    uint32_t embd, hc;  // token embedding width and streams in a final residual
  } target;
  uint32_t hc_lr, heads, kv_heads, head_dim, experts, used, ff, att_splits;
  uint32_t gu_type = QT_IQ4_NL, down_type = QT_IQ4_NL;
  std::optional<uint32_t> gguf_layer;
  // Standalone NextN descriptors index the files after the decoder's. No payload or mapping survives validation.
  std::vector<std::string> companion_files;
  std::map<std::string, GgufTensor> companion_tensors;
  std::string module;
  std::map<std::string, uint64_t> elements;  // validated BF16 words per tensor read by the raw loader

  uint32_t hc_dim() const { return target.hc * target.embd; }
  MtpSplit split(uint32_t cards) const;
};

// op is empty for a layer. Only routed modules need the number of experts.
using Module = std::string (*)(const std::string &op, uint32_t experts);

// target has passed shape_mismatches. Checks all raw tensors, including experts served from a quantised cache.
// If a planning manifest is present its BF16 shapes must describe the same tensors.
MtpShape read_mtp_shape(const std::string &dir, const Shape &target, const Tensors &tensors, Module module);

// Checks the NextN block embedded at blk.<target.layers>.* in the model GGUF.
MtpShape read_gguf_mtp_shape(const Shape &target, const Metadata &meta, const Tensors &tensors, Module module);

// Shard order for the direct reader at load and wake.
std::vector<std::string> weight_files(const GgufModel &gguf, const std::optional<MtpShape> &mtp);

// path names a decoder shard with embedded NextN, a standalone MTP GGUF, or a raw BF16 directory.
MtpShape open_mtp_shape(const std::string &path, const Shape &target, const GgufModel &gguf, Module module);

}  // namespace engine::qwen_family
