#include "models/qwen4/shape.h"
#include "models/qwen4/mtp_shape.h"
#include "models/qwen4/factory.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"

namespace engine::qwen4 {

static_assert(KV_PAGE_CELLS == Q_IDX_BLOCK, "a page is one indexer block");
static_assert(Q_ATT_SCALE * Q_ATT_SCALE * Q_ATT_D == 1.0f, "Q_ATT_SCALE is 1 / sqrt(Q_ATT_D)");
static_assert(3 * Q_ROPE_SEC_H >= Q_ROT / 2 - 1 && Q_ROPE_SEC_T + Q_ROPE_SEC_H + Q_ROPE_SEC_W == Q_ROT / 2,
              "rope3 turns every pair by one of the three positions");

Shape read_shape(const qwen_family::Metadata &meta, const qwen_family::Tensors &tensors) {
  return qwen_family::read_dimensions(meta, tensors, qwen_family::Projections::packed, 0);
}

std::vector<std::string> shape_mismatches(const Shape &s, const qwen_family::Tensors &tensors) {
  constexpr qwen_family::KernelSizes sizes{
      Q_EMBD, Q_HC, Q_HC_LR, Q_GDN_D, Q_GDN_CONV, Q_ATT_H, Q_ATT_KV, Q_ATT_D, Q_ROT,
      Q_IDX_H, Q_IDX_D, Q_IDX_TOPK, Q_IDX_BLOCK, Q_USED, Q_PLE_DIL, Q_PLE_HIST / Q_PLE_DIL + 1,
      Q_ROPE_BASE, Q_EPS, Q_ROPE_SEC_T, Q_ROPE_SEC_H, Q_ROPE_SEC_W};
  return qwen_family::check_dimensions(s, tensors, sizes);
}

std::string module(const std::string &op) { return op.empty() ? "qwen4_35b" : "qwen4_35b_" + op; }

bool matches_embedding(int64_t width) { return width == Q_EMBD; }

MtpShape read_mtp_shape(const std::string &dir, const Shape &target, const std::map<std::string, GgufTensor> &tensors) {
  return qwen_family::bind_mtp_shape(dir, target, tensors, [](uint32_t) { return module(""); });
}

MtpShape read_mtp_shape(const std::string &path, const Shape &target, const GgufModel &gguf) {
  return qwen_family::bind_mtp_shape(path, target, gguf, [](uint32_t) { return module(""); });
}

MtpShape read_gguf_mtp_shape(const Shape &target, const std::map<std::string, GgufValue> &meta,
                             const std::map<std::string, GgufTensor> &tensors) {
  return qwen_family::bind_gguf_mtp_shape(target, meta, tensors, [](uint32_t) { return module(""); });
}

std::vector<std::string> split_mismatches(const Shape &s, const qwen_family::Tensors &tensors, uint32_t n) {
  return qwen_family::check_split(s, tensors, n);
}

}  // namespace engine::qwen4
