// The pruned decode index against exhaustive integer dots, with ties, partial groups and permuted pages.
#include <algorithm>
#include <bit>
#include <numeric>
#include <vector>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

struct Key {
  int8_t v[Q_IDX_D];
  float scale;
};

void check(ze::Runtime &rt, ze::Library &lib, uint32_t C, uint32_t c) {
  constexpr uint32_t rows = 10, slots = 2, nbl = 2351, want = Q_IDX_BLOCKS + 1, words = 2 + 2 * want;
  const uint32_t npp = nbl * C, per = IDX_GROUP / C, groups = (npp + IDX_GROUP - 1) / IDX_GROUP;
  ze::List list(rt, 0, ze::List::immediate);
  std::vector<void *> mem;
  auto alloc = [&]<typename T>(T, size_t n) {
    auto *p = static_cast<T *>(rt.alloc_host(n * sizeof(T)));
    std::fill_n(p, n, T{});
    mem.push_back(p);
    return p;
  };
  auto keys = alloc(Key{}, slots * nbl);
  auto pt = alloc(0u, slots * npp), valid = alloc(0u, slots * groups);
  auto env = alloc(uint8_t{}, slots * groups * (2 * Q_IDX_D + 4));
  auto plan = alloc(StepPlan{}, 1);
  auto runs = alloc(PromptPlan{}, slots);
  auto hi = alloc(uint16_t{}, rows * Q_IDX_D * Q_IDX_H), lo = alloc(uint16_t{}, rows * Q_IDX_D * Q_IDX_H);
  auto scales = alloc(0.f, rows * Q_IDX_H), scores = alloc(0.f, rows * nbl), floor = alloc(0.f, rows);
  auto blocks = alloc(0u, rows * want), map = alloc(0u, rows * groups), cand = alloc(0u, rows * words);
  auto values = alloc(0.f, rows * want);
  auto query = [](uint32_t r, uint32_t d, uint32_t h) {
    int v = 16000 + (int)((r + h + d) % 251);
    return (d + h) % 2 ? v : -v;
  };
  for (uint32_t slot = 0; slot < slots; slot++) {
    runs[slot] = {npp * Q_IDX_BLOCK, 0, slot, 0};
    for (uint32_t b = 0; b < npp; b++) {
      uint32_t p = slot * npp + (nbl - 1 - b / C) * C + b % C;
      pt[slot * npp + b] = p;
      if (b % C != c) continue;
      auto &key = keys[p / C];
      uint32_t lb = b / C;
      // Seed ties at the boundary; alternate all-zero and high-scoring groups across two compaction waves.
      key.scale = lb < IDX_SEED ? 1.f : ((lb / per + slot) % 3);
      bool vary = key.scale == 2.f;
      if (vary) key.scale += (lb % 4) * 0.125f;
      for (uint32_t d = 0; d < Q_IDX_D; d++) {
        int v = vary ? 64 + (int)((lb * (d + 1)) % 64) : 127;
        key.v[d] = (d + slot) % 2 ? v : -v;
      }
    }
  }
  plan->nrows = rows;
  for (uint32_t r = 0; r < rows; r++) {
    uint32_t slot = r < STEP_MAX_RUN ? 0 : 1;
    plan->rows[r] = {slot, npp * Q_IDX_BLOCK - rows + r, 0, 0};
    for (uint32_t h = 0; h < Q_IDX_H; h++) {
      scales[r * Q_IDX_H + h] = 1.f / (h + 1);
      for (uint32_t d = 0; d < Q_IDX_D; d++) {
        auto i = (r * Q_IDX_D + d) * Q_IDX_H + h;
        int q = query(r, d, h);
        hi[i] = ggml_fp32_to_fp16((float)(q / 128));
        lo[i] = ggml_fp32_to_fp16((float)(q % 128));
      }
    }
  }
  list.launch(lib.get(0, "qwen4_35b_prompt", "p_idx_envelope"), {keys, pt, npp, runs, env, valid, c, C},
              groups, 1, slots, Q_IDX_D);
  list.synchronize();
  const uint32_t zero_group = IDX_SEED / per + (3 - IDX_SEED / per % 3) % 3;
  valid[zero_group + 3] = 0;
  auto kernel = [&](const char *name) { return lib.get(0, "qwen4_35b", name); };
  const uint32_t lanes = rt.cards()[0].is_hpg() ? 8 : 16;
  auto score = [&](uint32_t first, uint32_t count) {
    list.launch(kernel("idx_score"), {hi, lo, scales, keys, pt, npp, nbl, plan, scores, c, C, env, valid, floor, first},
                (count + 4 * per - 1) / (4 * per), rows, 1, 4 * lanes);
  };
  score(0, IDX_SEED);
  list.launch(kernel("idx_floor"), {scores, nbl, plan, floor, blocks, values, c, C}, rows, 1, 1, 1024);
  score(IDX_SEED, nbl - IDX_SEED);
  list.synchronize();
  EXPECT(scores[zero_group * per] < 0, "no group pruned");
  EXPECT(scores[(zero_group + 1) * per] == floor[0], "group at the cutoff was pruned");
  EXPECT(scores[(zero_group + 3) * per] == 0, "missing bound did not fall back to scoring");
  list.launch(kernel("idx_cand"), {scores, nbl, plan, blocks, values, cand, map, c, C}, rows, 1, 1, 1024);
  list.synchronize();
  for (uint32_t r = 0; r < rows; r++) {
    auto row = plan->rows[r];
    uint32_t nb = (row.pos + 1) / Q_IDX_BLOCK, own = (nb + C - 1 - c) / C;
    std::vector<float> exact(own);
    for (uint32_t lb = 0; lb < own; lb++) {
      auto &key = keys[pt[row.slot * npp + lb * C + c] / C];
      float s = 0;
      for (uint32_t h = 0; h < Q_IDX_H; h++) {
        int dot = 0;
        for (uint32_t d = 0; d < Q_IDX_D; d++) dot += query(r, d, h) * key.v[d];
        s = std::fma((float)std::max(dot, 0), scales[r * Q_IDX_H + h], s);
      }
      exact[lb] = s * key.scale;
    }
    std::vector<uint32_t> order(own);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return exact[a] > exact[b]; });
    order.resize(want);
    std::sort(order.begin(), order.end());
    auto *out = cand + r * words;
    EXPECT(out[0] == want, "row %u candidate count", r);
    for (uint32_t i = 0; i < want; i++)
      EXPECT(out[2 + 2 * i] == order[i] * C + c && std::bit_cast<float>(out[3 + 2 * i]) == exact[order[i]],
             "row %u candidate %u on card %u/%u", r, i, c, C);
  }
  for (auto p : mem) rt.free(p);
}

}  // namespace

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  for (uint32_t C : {1u, 2u})
    for (uint32_t c = 0; c < C; c++) check(rt, lib, C, c);
}
