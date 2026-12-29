// The host planner and native loader read the same sparse schedule.
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#include "models/shared/banks.h"
#include "models/shared/routing_profile.h"
#include "test_util.h"

using namespace engine::shared;

static void reject(auto fn) {
  try {
    fn();
    EXPECT(false, "accepted invalid expert banks");
  } catch (const std::invalid_argument &) {
  }
}

int main(int argc, char **argv) {
  EXPECT(argc == 2, "expected bank table");
  std::ifstream f(argv[1]);
  std::string role;
  std::getline(f, role);
  std::vector<ExpertBank> target, draft;
  std::vector<uint32_t> cuts{0};
  ExpertBank b{};
  uint32_t cut = 0;
  while (f >> role >> b.id >> b.layer >> b.experts >> b.used >> b.inputs >> b.hidden >> b.outputs >> cut) {
    if (role == "target") {
      target.push_back(b);
      cuts.push_back(cut);
    } else {
      EXPECT(role == "draft", "invalid role");
      draft.push_back(b);
    }
  }
  const BankLayout layout(target, cuts, draft);
  const std::vector<uint32_t> offsets{0, 64, 320, 480};
  EXPECT(std::ranges::equal(layout.offsets(), offsets) && layout.draft().size() == 1, "target offsets");
  EXPECT(layout.target()[1].id == 21 && layout.draft()[0].experts == 96, "identity");
  EXPECT(layout.blocks(0, 2) == std::make_pair(0u, 4u) && layout.blocks(2, 3) == std::make_pair(4u, 8u), "cuts");
  std::vector<float> use(layout.experts());
  auto row = layout.range(1).row(std::span(use));
  EXPECT(row.data() == use.data() + 64 && row.size() == 256, "expert row");
  try {
    layout.range(2).row(row);
    EXPECT(false, "short row");
  } catch (const std::out_of_range &) {
  }
  reject([&] { layout.require_layer_keys(); });
  const BankLayout sparse({{8, 2, 4, 1, 32, 32, 32}, {9, 4, 2, 2, 64, 32, 64}}, {0, 3, 5});
  std::ostringstream out;
  const std::vector<uint32_t> counts{0, 3, 2, 1, 2, 4};
  write_layer_profile(out, sparse, counts);
  EXPECT(out.str() == "2 0 0\n2 1 3\n2 2 2\n2 3 1\n4 0 2\n4 1 4\n", "layer IDs, not row numbers");
  std::istringstream in(out.str());
  EXPECT(std::ranges::equal(read_layer_profile(in, sparse), counts), "profile round trip");
  std::ostringstream empty;
  write_layer_profile(empty, sparse, std::vector<uint32_t>(sparse.experts()));
  EXPECT(empty.str().empty(), "omit silent banks");
  reject([&] { write_layer_profile(out, layout, counts); });
  reject([&] { write_layer_profile(out, sparse, {}); });
  for (auto bad : {"2 0 0\n2 0 1", "3 0 1", "2 4 0", "4 1 -1", "2 0 9x", "4 1 18446744073709551616"}) {
    std::istringstream invalid(bad);
    reject([&] { read_layer_profile(invalid, sparse); });
  }
  std::istringstream wider("# comment\n4 2 1\n2 1 18446744073709551615 # last\n");
  EXPECT(read_layer_profile(wider, sparse, true)[1] == UINT64_MAX, "superset and exact 64-bit counts");
  reject([&] { layout.blocks(1, 2); });
  reject([&] { BankLayout(target, {0, 3, 4, 8}); });
  reject([&] { BankLayout(target, {0, 0, 2, 8}); });
  reject([&] { BankLayout(target, cuts, {target[0]}); });
  for (uint32_t used : {0u, 65u}) {
    target[0].used = used;
    reject([&] { BankLayout(target, cuts); });
  }
  target[0].used = 4;
  target[0].experts = UINT32_MAX;
  reject([&] { BankLayout(target, cuts); });
  target[0].experts = 64;
  target[0].inputs = 0;
  reject([&] { BankLayout(target, cuts); });
}
