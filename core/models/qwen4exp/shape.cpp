#include "models/qwen4exp/shape.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"

namespace engine::qwen4exp {

static_assert(KV_PAGE_CELLS == Q_IDX_BLOCK, "a page is one indexer block");
static_assert(Q_ATT_SCALE * Q_ATT_SCALE * Q_ATT_D == 1.0f, "Q_ATT_SCALE is 1 / sqrt(Q_ATT_D)");
static_assert(3 * Q_ROPE_SEC_H >= Q_ROT / 2 - 1 && Q_ROPE_SEC_T + Q_ROPE_SEC_H + Q_ROPE_SEC_W == Q_ROT / 2,
              "rope3 turns every pair by one of the three positions");

Shape read_shape(const qwen_family::Metadata &meta, const qwen_family::Tensors &tensors) {
  return qwen_family::read_dimensions(meta, tensors, qwen_family::Projections::separate, 1);
}

std::vector<std::string> shape_mismatches(const Shape &s, const qwen_family::Tensors &tensors) {
  constexpr qwen_family::KernelSizes sizes{
      Q_EMBD, Q_HC, Q_HC_LR, Q_GDN_D, Q_GDN_CONV, Q_ATT_H, Q_ATT_KV, Q_ATT_D, Q_ROT,
      Q_IDX_H, Q_IDX_D, Q_IDX_TOPK, Q_IDX_BLOCK, Q_USED, Q_PLE_DIL, 0,
      Q_ROPE_BASE, Q_EPS, Q_ROPE_SEC_T, Q_ROPE_SEC_H, Q_ROPE_SEC_W};
  return qwen_family::check_dimensions(s, tensors, sizes);
}

std::string module(const std::string &op, uint32_t experts) {
  const std::string base = op.empty() ? "qwen4exp" : "qwen4exp_" + op;
  return experts == 256 ? base + "_e256" : base;
}

}  // namespace engine::qwen4exp
