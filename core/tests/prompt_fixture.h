// Prompt tokens and bitwise candidate equality for row-isolation tests.
#pragma once

#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "api/model.h"

namespace test {

inline std::vector<int32_t> tokens_of(std::string_view line) {
  const size_t key = line.find("\"tokens\":");
  if (key == line.npos) return {};
  const size_t start = line.find('[', key);
  if (start == line.npos) throw std::runtime_error("missing token array");
  line.remove_prefix(start + 1);
  std::vector<int32_t> tokens;
  for (;;) {
    const size_t next = line.find_first_not_of(" ,\t\r");
    if (next == line.npos) throw std::runtime_error("unterminated token array");
    line.remove_prefix(next);
    if (line.front() == ']') return tokens;
    int32_t token;
    auto [end, ec] = std::from_chars(line.data(), line.data() + line.size(), token);
    if (ec != std::errc{}) throw std::runtime_error("invalid token id");
    tokens.push_back(token);
    line.remove_prefix(end - line.data());
  }
}

inline bool same_candidates(const std::vector<engine::Candidate> &a, const std::vector<engine::Candidate> &b) {
  if (a.empty() || a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++)
    if (a[i].token != b[i].token || !std::isfinite(a[i].logit) ||
        std::memcmp(&a[i].logit, &b[i].logit, sizeof(a[i].logit)) != 0)
      return false;
  return true;
}

}  // namespace test
