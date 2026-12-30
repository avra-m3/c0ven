// Native bank keys and placement rows for a Nano schedule, without a checkpoint or device.
#include <sstream>

#include "load/routing.h"
#include "models/nemochonk/placement.h"
#include "test_util.h"
#include "util/json.h"

using namespace engine::nemochonk;

static void reject(auto fn) {
  try {
    fn();
    EXPECT(false, "accepted invalid Nano placement");
  } catch (const std::invalid_argument &) {
  }
}

int main() {
  auto pattern = target_params().at("hybrid_layer_pattern").string;
  const auto banks = bank_layout(pattern, true);
  EXPECT(banks.target().size() == 28 && banks.experts() == 28 * 512 && banks.draft().size() == 1,
         "target and head have separate ledgers");
  EXPECT(banks.draft()[0].id == 72 && banks.draft()[0].layer == 0, "head identity");
  EXPECT(banks.blocks(0, 1) == std::make_pair(0u, 7u) && banks.blocks(1, 28) == std::make_pair(7u, 72u),
         "group boundaries keep mixers and shortcuts together");
  std::ostringstream wire;
  for (const auto &b : banks.target()) {
    EXPECT(b.layer == b.id && pattern.at(b.layer + 1) == 'E' && b.used == 10 && b.experts == 512,
           "bank keys and route count");
    EXPECT(b.inputs == 768 && b.hidden == 4096 && b.outputs == b.inputs, "latent product");
    wire << b.layer << " 2 100 410";
    for (uint32_t id = 0; id < b.experts; ++id) wire << ' ' << (id == 511 || id == b.id ? 10 : 0);
    wire << '\n';
  }
  std::istringstream input(wire.str() + "planes 1 8 16\n");
  const auto plan = read_placement(input, banks, 1);
  std::string next;
  input >> next;
  EXPECT(next == "planes", "preserve rank slices");
  auto uniform = plan;
  std::vector<uint32_t> counts(banks.experts());
  for (size_t i = 0; i < plan.size(); ++i) {
    const auto &p = plan[i];
    EXPECT(p.gpu == 1 && p.host == 100 && p.disk == 411, "lower cap must not grow the arena");
    EXPECT(p.order.front() == p.layer && p.order[1] == 511, "stable tie at the cache boundary");
    auto row = banks.range(i).row(std::span(counts));
    row[p.layer] = row[511] = 10;
    uniform[i].order.clear();
  }
  apply_placement(uniform, counts);
  for (size_t i = 0; i < plan.size(); ++i)
    EXPECT(plan[i].order == uniform[i].order, "placement differs from the uniform adapter");
  // A rank that widens and narrows its cache must not keep the lowest resident IDs.
  for (size_t i = 0; i < plan.size(); ++i) {
    auto row = banks.range(i).row(std::span(counts));
    row[511] = 20;
    uniform[i].gpu = 2;
    --uniform[i].disk;
  }
  apply_placement(uniform, counts);
  for (const auto &p : uniform) {
    const auto both = engine::expert_slots(p.order, 2);
    const auto one = engine::expert_slots(p.order, 1);
    EXPECT(both[0] == p.layer && both[1] == 511, "cache slots not sorted by ID");
    EXPECT(one[0] == 511 && one[1] == p.layer, "lost highest priority when shrinking the cache");
  }
  for (auto bad : {"5 1 0", "5 2 100 410 -1", "5 2 100 410 4294967296", "6 2 100 410"}) {
    std::istringstream malformed(bad);
    reject([&] { read_placement(malformed, banks, -1); });
  }
  uniform.back().disk++;
  reject([&] { apply_placement(uniform, counts); });
  pattern[5] = '-';
  reject([&] { bank_layout(pattern, false); });
}
