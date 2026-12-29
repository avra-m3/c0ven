// CPU regression for prompt counts and cold cache slots.
#include <array>
#include <cstdio>
#include <stdexcept>

#include "load/routing.h"

int main() try {
  using engine::expert_order;
  using Order = std::vector<uint32_t>;

  // Adjacent large profile counts must stay distinct even above double's integer precision.
  constexpr uint64_t big = 1ull << 60;
  const std::vector<uint64_t> profile{big, big + 1, big + 1, 0, 0, big + 2};
  if (expert_order(6, 2, 0, std::span(profile)) != Order{1, 5, 2, 0, 3, 4})
    throw std::runtime_error("profile precision, boundary tie or slot order");
  if (expert_order<uint64_t>(6, 2, 1, {}) != Order{0, 1, 2, 3, 4, 5})
    throw std::runtime_error("missing profile must cache the first IDs");

  if (expert_order(3, 1, std::span(profile).last(3)) != Order{2, 0, 1})
    throw std::runtime_error("row with independent expert count");
  try {
    expert_order(3, 1, std::span(profile));
    throw std::runtime_error("accepted oversized bank profile");
  } catch (const std::out_of_range &) {
  }

  // The second layer already has decode counts. A prompt adds to them, with 20 rows per decode token.
  std::vector<float> use{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 2};
  const std::array<uint32_t, 16> prompt{1, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 0, 20, 20, 0, 20};
  engine::add_prompt_routing(use, prompt);
  const std::vector<float> expected{1.05f, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 4, 1, 0, 3};
  if (use != expected) throw std::runtime_error("weighted prompt counts");
  const std::span<const float> counts(use);
  if (expert_order(8, 4, 1, counts) != Order{1, 3, 4, 7, 2, 5, 0, 6})
    throw std::runtime_error("layer offset, cache slots or uncached rank");
  if (expert_order(8, 0, 1, counts) != Order{4, 7, 3, 1, 2, 5, 0, 6} ||
      expert_order(8, 8, 1, counts) != Order{0, 1, 2, 3, 4, 5, 6, 7} ||
      expert_order(8, 99, 1, counts) != Order{0, 1, 2, 3, 4, 5, 6, 7})
    throw std::runtime_error("empty, full or over-requested cache");
  bool threw = false;
  try {
    (void)expert_order(8, 4, 2, counts);
  } catch (const std::out_of_range &) {
    threw = true;
  }
  if (!threw) throw std::runtime_error("short profile must throw");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "routing: %s\n", e.what());
  return 1;
}
