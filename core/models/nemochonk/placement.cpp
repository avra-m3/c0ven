#include "models/nemochonk/placement.h"

#include <charconv>
#include <istream>
#include <stdexcept>

#include "load/routing.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/router.h"

namespace engine::nemochonk {

shared::BankLayout bank_layout(std::string_view pattern, bool draft) {
  auto bank = [](uint32_t id, uint32_t layer) {
    return shared::ExpertBank{id, layer, Router::experts, Router::used, Router::latent, Experts::hidden, Router::latent};
  };
  std::vector<shared::ExpertBank> target, head;
  std::vector<uint32_t> cuts{0};
  if (pattern.size() != draft_layer) throw std::invalid_argument("invalid Nano schedule length");
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != 'E') continue;
    if (!i || (pattern[i - 1] != 'M' && pattern[i - 1] != '*'))
      throw std::invalid_argument("Nano shortcut without a mixer");
    target.push_back(bank(i - 1, i - 1));
    cuts.push_back(i + 1);
  }
  if (target.size() != routed_layers) throw std::invalid_argument("wrong number of Nano shortcuts");
  cuts.back() = uint32_t(pattern.size());
  if (draft) head.push_back(bank(draft_layer, 0));
  return {std::move(target), std::move(cuts), std::move(head)};
}

static void place(std::vector<LayerPlan> &plan, shared::BankRows banks, std::span<const uint32_t> counts, int32_t limit) {
  if (limit > int32_t(Router::experts)) throw std::invalid_argument("Nano has only 512 experts per layer");
  if (plan.size() != routed_layers || banks.size() != plan.size() || counts.size() != banks.experts())
    throw std::invalid_argument("expected 28 Nano placement rows and 512 counts per row");
  std::vector<float> use(counts.size());
  add_prompt_routing(use, counts);
  for (uint32_t i = 0; i < plan.size(); ++i) {
    const auto range = banks.range(i);
    auto &p = plan[i];
    if (range.count != Router::experts || uint64_t(p.gpu) + p.host + p.disk != range.count ||
        (i && p.layer <= plan[i - 1].layer))
      throw std::invalid_argument("invalid Nano placement row " + std::to_string(i));
    // A direct ABI caller can lower the plan's cap, but cannot enlarge its host arena.
    if (limit >= 0 && p.gpu > uint32_t(limit)) {
      p.disk += p.gpu - uint32_t(limit);
      p.gpu = uint32_t(limit);
    }
    p.order = expert_order<float>(range.count, p.gpu, range.row(std::span(use)));
  }
}

void apply_placement(std::vector<LayerPlan> &plan, std::span<const uint32_t> counts, int32_t limit) {
  place(plan, {routed_layers, Router::experts}, counts, limit);
}

std::vector<LayerPlan> read_placement(std::istream &input, const shared::BankLayout &banks, int32_t limit) {
  std::string token;
  auto number = [&]() {
    if (!(input >> token)) throw std::invalid_argument("incomplete Nano placement");
    uint32_t value;
    const auto last = token.data() + token.size();
    const auto [end, error] = std::from_chars(token.data(), last, value);
    if (error != std::errc{} || end != last) throw std::invalid_argument("invalid Nano placement count");
    return value;
  };
  std::vector<LayerPlan> plan;
  std::vector<uint32_t> counts(banks.experts());
  for (size_t i = 0; i < banks.target().size(); ++i) {
    LayerPlan p{number(), number(), number(), number()};
    if (p.layer != banks.target()[i].layer) throw std::invalid_argument("Nano placement layer mismatch");
    plan.push_back(p);
    auto counts_row = banks.range(i).row(std::span(counts));
    for (auto &n : counts_row) n = number();
  }
  place(plan, banks, counts, limit);
  return plan;
}

}  // namespace engine::nemochonk
