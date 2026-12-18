// Merge the cards' top-k lists in vocabulary order for equal logits.
#pragma once

#include <algorithm>

#include "api/model.h"

namespace engine {
inline void merge_candidates(std::vector<Candidate> &out, size_t k) {
  std::sort(out.begin(), out.end(), [](const Candidate &a, const Candidate &b) {
    return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
  });
  if (out.size() > k) out.resize(k);
}
}  // namespace engine
