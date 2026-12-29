// The host planner and native loader read the same sparse schedule.
#include <fstream>
#include <string>

#include "models/shared/banks.h"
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
