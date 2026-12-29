// Every Qwen decoder block has one routed bank. NextN has its own experts and no target cache slots.
#pragma once

#include "models/shared/banks.h"
#include "models/shared/qwen-family/mtp_shape.h"

namespace engine::qwen_family {

inline shared::BankLayout bank_layout(const auto &s, const std::optional<MtpShape> &head = {}) {
  std::vector<shared::ExpertBank> target, draft;
  std::vector<uint32_t> cuts{0};
  for (uint32_t i = 0; i < s.layers; ++i) {
    target.push_back({i, i, s.experts, s.used, s.embd, s.ff, s.embd});
    cuts.push_back(i + 1);
  }
  if (head)
    draft.push_back({s.layers, 0, head->experts, head->used, head->target.embd, head->ff, head->target.embd});
  return {std::move(target), std::move(cuts), std::move(draft)};
}

}  // namespace engine::qwen_family
