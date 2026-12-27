// Qwen router widths, row strides and the prompt tile scan against host results, without a model.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "moe_tile.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t rows = 3, capacity = 2 * MOE_SCAN_WG + 1, max_used = 10;

struct Scratch {
  PromptPlan pp;
  StepPlan step;
  float logits[rows * (capacity + 1)], weights[rows * max_used];
  int ids[rows * max_used], slots[rows * max_used], map[capacity], stage[capacity];
  uint32_t misses[rows], ngroups, count[capacity], base[capacity], cursor[capacity], prof[capacity], nc, ns;
  MoeGroup groups[rows * max_used];
  MoeTile cached[capacity * 2], staged[capacity * 2];
};

void check_routing(Scratch &s, uint32_t n, uint32_t used, uint32_t nr, bool decode) {
  for (uint32_t r = 0; r < nr; ++r) {
    const float *x = s.logits + r * (n + 1);
    std::vector<int> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return x[a] > x[b]; });
    double sum = 0;
    for (uint32_t k = 0; k < used; ++k) sum += std::exp((double)x[expected[k]]);
    uint32_t misses = 0;
    for (uint32_t k = 0; k < used; ++k) {
      const uint32_t i = r * used + k;
      EXPECT(s.ids[i] == expected[k], "width %u, row %u, rank %u: %d != %d", n, r, k, s.ids[i], expected[k]);
      EXPECT(std::abs(s.weights[i] - std::exp((double)x[expected[k]]) / sum) < 1e-5, "router weight at %u", i);
      if (decode) {
        EXPECT(s.slots[i] == s.map[expected[k]], "slot at %u", i);
        misses += s.slots[i] < 0;
      }
    }
    if (decode) EXPECT(s.misses[r] == misses, "miss count at row %u", r);
  }
}

void check_scan(Scratch &s, uint32_t n) {
  uint32_t first = 0, nc = 0, ns = 0;
  for (uint32_t e = 0; e < n; ++e) {
    const uint32_t count = e % (MOE_TILE + 2);
    EXPECT(s.base[e] == first && s.prof[e] == count && !s.count[e] && !s.cursor[e], "scan of expert %u", e);
    const bool hit = s.map[e] >= 0;
    if (hit || count > 1) {
      for (uint32_t i = 0; i < count; i += MOE_TILE) {
        const auto &t = hit ? s.cached[nc++] : s.staged[ns++];
        EXPECT(t.expert == e && t.slot == (uint32_t)(hit ? s.map[e] : s.stage[e]) && t.start == first + i &&
                   t.count == std::min<uint32_t>(count - i, MOE_TILE),
               "bad tile for expert %u", e);
      }
    }
    first += count;
  }
  EXPECT(s.nc == nc && s.ns == ns, "wrong tile totals for %u experts", n);
}

}  // namespace

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  auto *s = static_cast<Scratch *>(rt.alloc_host(sizeof(Scratch)));
  for (const uint32_t used : {8u, 10u}) {
    for (const uint32_t n : {used, 31u, 256u, 383u, 512u, 513u, capacity}) {
      const std::string suffix = used == 10 && n == 256 ? "_e256" : "";
      const std::string base = used == 8 ? "qwen4_35b" : "qwen4exp";
      const std::string prompt = base + "_prompt" + suffix, layer = base + suffix;
      *s = {};
      s->pp.n = s->step.nrows = rows;
      for (uint32_t e = 0; e < n; ++e) {
        s->map[e] = e % 2 ? -1 : (int)e;
        s->stage[e] = (int)n - (int)e;
        s->count[e] = e % (MOE_TILE + 2);
        s->cursor[e] = 1;
        // Equal keys, the final expert winning, and one lane supplying all winners.
        s->logits[e] = -1;
        s->logits[n + 1 + e] = (float)e / n;
        s->logits[2 * (n + 1) + e] = e % 32 == 0 ? 1.0f : -2.0f;
      }
      for (uint32_t r = 0; r < rows; ++r) s->logits[r * (n + 1) + n] = 99;
      const float *x = nullptr;
      void *jobs = nullptr;
      list.launch(lib.get(0, layer, "router"),
                  {&s->logits[0], &s->map[0], x, &s->ids[0], &s->weights[0], &s->slots[0], &s->misses[0], jobs,
                   &s->step, n}, rows, 1, 1, 16);
      list.synchronize();
      check_routing(*s, n, used, rows, true);
      for (uint32_t nr : {1u, rows}) {
        std::fill_n(&s->ids[0], nr * used, -1);
        s->step.nrows = nr;
        list.launch(lib.get(0, layer, "router_group"),
                    {&s->logits[0], &s->map[0], x, &s->ids[0], &s->weights[0], &s->slots[0], &s->misses[0], jobs,
                     &s->step, &s->groups[0], &s->ngroups, n}, 1, 1, 1, MOE_GROUP_WG(STEP_MAX_ROWS));
        list.synchronize();
        check_routing(*s, n, used, nr, true);
        EXPECT(s->ngroups && s->ngroups <= nr * used, "no cached groups");
      }
      std::fill_n(&s->ids[0], rows * used, -1);
      list.launch(lib.get(0, prompt, "p_router"), {&s->logits[0], &s->pp, &s->ids[0], &s->weights[0], n}, 1, 1, 1, 128);
      list.launch(lib.get(0, prompt, "p_moe_scan"),
                  {&s->count[0], &s->map[0], &s->stage[0], &s->base[0], &s->cursor[0], &s->cached[0], &s->nc,
                   &s->staged[0], &s->ns, &s->prof[0], 1u, n}, 1, 1, 1, MOE_SCAN_WG);
      list.synchronize();
      check_routing(*s, n, used, rows, false);
      check_scan(*s, n);
    }
  }
  rt.free(s);
  std::puts("qwen_router_test: ok");
}
