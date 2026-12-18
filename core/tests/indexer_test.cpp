// Qwen's decode and prompt indexers against a full CPU sort of the complete blocks.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t D = Q_IDX_D, H = Q_IDX_H, B = Q_IDX_BLOCK, K = Q_IDX_BLOCKS, width = Q_IDX_CELLS;
constexpr uint32_t words = 2 * (K + 1) + 2, rows = 19, npp = 2054, length = 8193;
static_assert(npp * B >= length + rows - 1 && npp % 2 == 0);
using Key = std::array<float, D>;
using Query = std::array<Key, H + 1>;
using Blocks = std::vector<uint32_t>;

void check(const Query &q, const std::vector<Key> &keys, uint32_t len, bool prompt, uint32_t cards,
           const float *all_scores, const uint32_t *all_cand, const uint32_t *cells, uint32_t count) {
  const char *path = prompt ? "prompt" : "decode";
  const uint32_t nb = len > width ? len / B : 0;
  std::vector<double> score(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    for (uint32_t h = 0; h < H; ++h) {
      double dot = std::inner_product(q[h].begin(), q[h].end(), keys[b].begin(), 0.0);
      score[b] += std::max(0.0, dot);
    }
  }
  Blocks rank(nb);
  std::iota(rank.begin(), rank.end(), 0u);
  std::stable_sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
  for (uint32_t c = 0; c < cards; ++c) {
    const auto *scores = all_scores + c * rows * (npp / cards);
    const auto *cand = all_cand + c * rows * words;
    for (uint32_t i = 0; i < npp / cards; ++i) {
      uint32_t b = i * cards + c;
      double want = b < nb ? score[b] : -1;
      EXPECT(scores[i] == want, "%s len=%u block=%u score %.9g expected %.9g", path, len, b, scores[i], want);
    }
    Blocks best;
    for (auto b : rank)
      if (b % cards == c && best.size() < K + 1) best.push_back(b);
    std::sort(best.begin(), best.end());
    EXPECT(cand[0] == best.size(), "%s len=%u card=%u candidates=%u expected %zu", path, len, c, cand[0], best.size());
    for (uint32_t i = 0; i < best.size(); ++i) {
      float s;
      std::memcpy(&s, cand + 3 + 2 * i, sizeof(s));
      EXPECT(cand[2 + 2 * i] == best[i] && s == score[best[i]],
             "%s len=%u card=%u candidate %u (%u, %.9g) expected (%u, %.9g)", path, len, c, i,
             cand[2 + 2 * i], s, best[i], score[best[i]]);
    }
  }

  Blocks expected;
  if (nb) {
    std::sort(rank.begin(), rank.begin() + K);
    for (uint32_t i = 0; i < K; ++i)
      for (uint32_t j = 0; j < B; ++j) expected.push_back(rank[i] * B + j);
    for (uint32_t j = 0; j < width - K * B - len % B; ++j) expected.push_back(rank[K] * B + j);
    // Prompt keeps whole blocks aligned. Decode visits even the partial block in position order.
    if (!prompt) std::sort(expected.begin(), expected.end());
  }
  for (uint32_t i = nb * B; i < len; ++i) expected.push_back(i);
  EXPECT(count == expected.size(), "%s len=%u cells=%u expected %zu", path, len, count, expected.size());
  for (uint32_t i = 0; i < count; ++i)
    EXPECT(cells[i] == expected[i], "%s len=%u cell %u got %u expected %u", path, len, i, cells[i], expected[i]);
}

template <class Launch>
void benchmark(ze::Runtime &rt, Launch decode) {
  constexpr unsigned repeats = 64;
  auto *ts = static_cast<uint64_t *>(rt.alloc_host(2 * sizeof(uint64_t)));
  std::array<double, 9> times;
  double warmup = 0;
  {
    ze::List batch(rt, 0, ze::List::regular);
    batch.timestamp(ts);
    batch.barrier();
    for (unsigned i = 0; i < repeats; ++i) decode(batch);
    batch.barrier();
    batch.timestamp(ts + 1);
    batch.close();
    const auto &card = rt.cards()[0];
    auto run = [&] {
      batch.execute();
      batch.synchronize();
      auto ticks = (ts[1] - ts[0]) & card.timestamp_mask;
      EXPECT(ticks && card.timer_hz, "invalid device timestamps");
      return double(ticks) / card.timer_hz;
    };
    while (warmup < 0.2) warmup += run();
    for (auto &t : times) t = run() * 1e6 / repeats;
  }
  std::sort(times.begin(), times.end());
  std::printf("idx_score + idx_cand + idx_merge length=%u warmup_ms=%.2f batches=%zu triples/batch=%u "
              "us/triple min/median/max=%.3f/%.3f/%.3f\n",
              length, warmup * 1e3, times.size(), repeats, times.front(), times[times.size() / 2], times.back());
  rt.free(ts);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  auto q4 = [&](const char *name) { return lib.get(0, name[0] == 'p' ? "qwen4exp_prompt" : "qwen4exp", name); };
  auto score = q4("idx_score"), cand = q4("idx_cand"), merge = q4("idx_merge");
  auto xmx = lib.get(0, "qwen4exp_attn", "p_idx_score_xmx");
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *run = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  *plan = {};
  std::vector<void *> allocations;
  auto alloc = [&](size_t bytes) {
    allocations.push_back(rt.alloc_device(0, bytes));
    return allocations.back();
  };
  void *pt = alloc(2 * npp * sizeof(uint32_t)), *iq = alloc(rows * sizeof(Query));
  auto *pool = static_cast<Key *>(alloc(npp * sizeof(Key)));
  void *kh = alloc(npp * D * 2), *kl = alloc(npp * D * 2);
  void *qh = alloc(rows * H * D * 2), *ql = alloc(rows * H * D * 2);
  auto *scores = static_cast<float *>(alloc(rows * npp * sizeof(float)));
  auto *candidates = static_cast<uint32_t *>(alloc(2 * rows * words * sizeof(uint32_t)));
  void *blocks = alloc(rows * (K + 1) * 4), *bscores = alloc(rows * (K + 1) * 4);
  void *merged = alloc(rows * 2 * (K + 1) * 4), *cells = alloc(rows * width * 4), *counts = alloc(rows * 4);
  std::vector<float> values(rows * npp);
  Blocks pairs(2 * rows * words), selected(rows * width), sizes(rows);

  std::mt19937 rng(519);
  std::vector<Key> keys(npp), physical(npp);
  std::array<Query, rows> queries;
  // Dyadic products sum exactly in float. Put a nonzero fp16 residual on only one operand per dimension.
  auto fill = [&](Key &k) {
    for (float &x : k) x = (int(rng() % 9) - 4) / 4.f;
  };
  for (auto &k : keys) {
    fill(k);
    k[0] = 1 + 1 / 4096.f;
    k[1] = 1;
  }
  for (auto &q : queries)
    for (auto &h : q) {
      fill(h);
      h[0] = 1;
      h[1] = 1 + 1 / 4096.f;
    }
  queries[2] = {};  // All blocks tie at both the per-card and global cutoffs.
  list.copy(iq, queries.data(), sizeof(queries));
  Blocks table(2 * npp);
  std::iota(table.begin(), table.begin() + npp, 0u);
  for (uint32_t C : {1u, 2u}) {
    const uint32_t nbl = npp / C;
    // Shuffle within each owner's pages. Each logical card has its own compact key pool on device zero.
    Blocks pages(nbl);
    std::iota(pages.begin(), pages.end(), 0u);
    for (uint32_t c = 0; c < C; ++c) {
      std::shuffle(pages.begin(), pages.end(), rng);
      for (uint32_t i = 0; i < nbl; ++i) {
        table[npp + i * C + c] = pages[i] * C + c;
        physical[c * nbl + pages[i]] = keys[i * C + c];
      }
    }
    list.copy(pt, table.data(), table.size() * 4);
    list.copy(pool, physical.data(), physical.size() * sizeof(Key));
    auto test_case = [&](bool prompt, uint32_t first, uint32_t n) {
      *run = {n, first - 1, 1, 0};
      if (!prompt) {
        plan->nrows = n;
        for (uint32_t r = 0; r < n; ++r) {
          plan->rows[r].pos = first + r - 1;
          plan->rows[r].slot = 1;
        }
      }
      std::fill(values.begin(), values.end(), -1.f);
      list.copy(scores, values.data(), values.size() * 4);
      auto launch = [&](ze::List &L) {
        if (prompt) L.launch(q4("p_idx_qsplit"), {iq, qh, ql}, n, 1, 1, D);
        for (uint32_t c = 0; c < C; ++c) {
          auto *k = pool + c * nbl;
          auto *s = scores + c * rows * nbl;
          auto *out = candidates + c * rows * words;
          if (prompt) {
            L.launch(q4("p_idx_ksplit"), {k, pt, npp, nbl, run, kh, kl, c, C}, nbl, 1, 1, D);
            L.launch(xmx, {qh, ql, kh, kl, pt, npp, nbl, run, s, c, C}, (nbl + 127) / 128, (n + 15) / 16, 1, 64);
            L.launch(q4("p_idx_cand"), {s, nbl, run, blocks, bscores, out, c, C}, n, 1, 1, 1024);
          } else {
            L.launch(score, {iq, k, pt, npp, nbl, plan, s, c, C}, (nbl + 63) / 64, n, 1, 64);
            L.launch(cand, {s, nbl, plan, blocks, bscores, out, c, C}, n, 1, 1, 1024);
          }
        }
        if (prompt) {
          auto *peer = C == 2 ? candidates + rows * words : nullptr;
          L.launch(q4("p_idx_merge"), {candidates, peer, run, merged, blocks, bscores, cells, counts}, n, 1, 1, 1024);
        } else {
          L.launch(merge, {candidates, C, rows, plan, merged, blocks, bscores, cells, counts}, n, 1, 1, 1024);
        }
      };
      launch(list);
      list.copy(values.data(), scores, values.size() * 4);
      list.copy(pairs.data(), candidates, pairs.size() * 4);
      list.copy(selected.data(), cells, n * width * 4);
      list.copy(sizes.data(), counts, n * 4);
      list.synchronize();
      for (uint32_t r = 0; r < n; ++r)
        check(queries[r], keys, first + r, prompt, C, values.data() + r * nbl, pairs.data() + r * words,
              selected.data() + r * width, sizes[r]);
      std::printf("%s cards=%u lengths=%u..%u OK\n", prompt ? "prompt" : "decode", C, first, first + n - 1);
      if (!prompt && C == 1 && n == 1 && first == length) benchmark(rt, launch);
    };
    for (bool prompt : {false, true}) {
      test_case(prompt, 34, 1);
      test_case(prompt, width, 5);
      test_case(prompt, length - 1, prompt ? rows : 5);
    }
    if (C == 1) test_case(false, length, 1);
  }
  for (void *p : allocations) rt.free(p);
  rt.free(run);
  rt.free(plan);
  return 0;
}
