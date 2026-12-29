// Bind the file dimensions to this model's kernels.
#pragma once

#include "models/shared/qwen-family/shape.h"

namespace engine::qwen4exp {

using qwen_family::Shape;

// The file's sizes, from GgufModel::metadata() and tensors(). Throws when a key or output.weight is missing, a value
// has the wrong kind, or a size does not fit in 32 bits.
Shape read_shape(const qwen_family::Metadata &meta, const qwen_family::Tensors &tensors);

// One line for each way the file differs from the sizes fixed at build time,
// breaks a rule, or has expert tensors that differ from its own sizes; empty when the build can run it. attn(),
// attn_layers(), idx_blocks() and what is made from it need this to be empty: they divide by a size it checks.
std::vector<std::string> shape_mismatches(const Shape &s, const qwen_family::Tensors &tensors);

// Select the tuned module when available; the base module accepts every supported count.
std::string expert_module(const std::string &base, uint32_t experts);

// The same for sharing the model between n cards: each card takes an equal share of the heads, the expert width and the
// vocabulary, and a share of a layer's down experts is a whole number of blocks.
std::vector<std::string> split_mismatches(const Shape &s, const qwen_family::Tensors &tensors, uint32_t n);

}  // namespace engine::qwen4exp
