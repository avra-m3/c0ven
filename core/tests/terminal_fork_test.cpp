// A terminal sibling competes with the whole path to the last draft, not just its last token.
#include <limits>
#include <stdexcept>

#include "api/terminal_fork.h"

using namespace engine;

int main() {
  using Rows = std::vector<std::vector<Candidate>>;
  const auto expect = [](const Rows &rows, uint32_t depth = 0, int32_t token = kNoToken) {
    auto f = terminal_fork(rows);
    if (f ? f->depth != depth || f->token != token : token != kNoToken)
      throw std::runtime_error("wrong terminal sibling");
  };
  const std::vector<Candidate> tie{{1, 0}, {2, 0}}, likely{{3, 4}, {4, 0}}, certain{{5, 0}};
  expect({});
  expect({tie});
  expect({tie, certain});
  expect({certain, tie});
  expect({likely, likely, likely});
  expect({tie, tie}, 0, 2);
  expect({likely, tie, tie}, 1, 2);
  expect({tie, {}, tie});
  expect({tie, {{1, std::numeric_limits<float>::infinity()}}});
  expect(Rows(STEP_MAX_RUN - 1, tie), 0, 2);
  expect(Rows(STEP_MAX_RUN, tie));
  // An earlier, less likely runner-up can win after weighting by the chance of reaching each fork.
  expect({{{6, 10000}, {7, 9999.5f}}, tie, tie}, 0, 7);
}
