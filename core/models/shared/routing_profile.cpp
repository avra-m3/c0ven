#include "models/shared/routing_profile.h"

#include <algorithm>
#include <charconv>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>

namespace engine::shared {
namespace {

void skip_space(std::string_view &s) {
  const auto n = s.find_first_not_of(" \t\r");
  s.remove_prefix(std::min(n, s.size()));
}

template <typename T>
T field(std::string_view &s) {
  skip_space(s);
  const auto n = s.find_first_of(" \t\r");
  const auto token = s.substr(0, n);
  T value{};
  auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
  if (error != std::errc{} || end != token.data() + token.size())
    throw std::invalid_argument("invalid routing profile field");
  s.remove_prefix(token.size());
  return value;
}

}  // namespace

std::vector<uint64_t> read_layer_profile(std::istream &input, const BankLayout &layout, bool allow_superset) {
  layout.require_layer_keys();
  std::unordered_map<uint32_t, BankRange> by_layer;
  for (size_t i = 0; i < layout.target().size(); ++i) by_layer.emplace(layout.target()[i].layer, layout.range(i));
  std::vector<uint64_t> counts(layout.experts());
  std::vector<bool> seen(counts.size());
  std::string line;
  while (std::getline(input, line)) {
    auto s = std::string_view(line).substr(0, line.find('#'));
    skip_space(s);
    if (s.empty()) continue;
    const auto layer = field<uint32_t>(s);
    const auto expert = field<uint32_t>(s);
    const auto count = field<uint64_t>(s);
    skip_space(s);
    if (!s.empty()) throw std::invalid_argument("extra routing profile fields");
    const auto it = by_layer.find(layer);
    if (it == by_layer.end() || expert >= it->second.count) {
      if (allow_superset) continue;
      throw std::invalid_argument("routing profile ID outside the model");
    }
    const auto at = it->second.offset + expert;
    if (seen[at]) throw std::invalid_argument("duplicate expert in routing profile");
    seen[at] = true;
    counts[at] = count;
  }
  if (!input.eof()) throw std::runtime_error("cannot read routing profile");
  return counts;
}

void write_layer_profile(std::ostream &out, const BankLayout &layout, std::span<const uint32_t> counts) {
  layout.require_layer_keys();
  if (counts.size() != layout.experts()) throw std::invalid_argument("wrong routing profile size");
  for (size_t i = 0; i < layout.target().size(); ++i) {
    const auto row = layout.range(i).row(counts);
    if (std::ranges::none_of(row, [](uint32_t n) { return n != 0; })) continue;
    for (size_t e = 0; e < row.size(); ++e) out << layout.target()[i].layer << ' ' << e << ' ' << row[e] << '\n';
  }
}

}  // namespace engine::shared
