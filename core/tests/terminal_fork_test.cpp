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
  const auto spare = terminal_fork(Rows{tie}, 0, true);
  if (!spare || !spare->append || spare->depth || spare->token != 2)
    throw std::runtime_error("unused row did not preserve the primary");
  if (terminal_fork(Rows{tie}, 2, true) || terminal_fork(Rows{tie}, 0, false))
    throw std::runtime_error("cross-page or unbudgeted sibling");
  const auto local = terminal_fork(Rows{tie, tie, tie, tie}, 2, true);
  if (!local || local->append || local->depth != 1)
    throw std::runtime_error("best reachable replacement lost");
  SpareRowPrice price;
  const auto weak = terminal_fork(Rows{likely}, 0, true);
  if (!weak || !weak->append || price.take(2, weak->score))
    throw std::runtime_error("weak sibling must be observable but declined at first");
  if (price.take(2, 0.2) || !price.take(2, 0.3) || price.take(STEP_MAX_RUN, 0.5))
    throw std::runtime_error("wrong cold decision");
  for (int i = 0; i < 16; ++i) {
    price.window(2, 10, 2);
    price.window(3, 11, 2);
    price.window(4, 15, 2);
  }
  if (!price.take(2, 0.2) || price.take(3, 0.4))
    throw std::runtime_error("width cost ignored");
  for (int i = 0; i < 48; ++i) price.observe(0.3, false);
  if (price.take(2, 0.3) || !price.take(2, 0.4))
    throw std::runtime_error("misses must affect only their score band");
  for (int i = 0; i < 48; ++i) price.observe(0.3, true);
  if (!price.take(2, 0.3)) throw std::runtime_error("declined wins did not restore the row");
}
