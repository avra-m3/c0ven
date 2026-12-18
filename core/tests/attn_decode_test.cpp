// Qwen decode attention over paged Q8_0 keys and values against one double precision softmax per head.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t H = Q_ATT_H, KV = Q_ATT_KV, D = Q_ATT_D, O = H * D;
constexpr uint32_t splits = (Q_IDX_CELLS + 63) / 64, npp = 2049, page = KV_PAGE_CELLS;
constexpr uint32_t length = (npp - 1) * page + 1;
static_assert(page == 4 && H == 24 && KV == 2 && D == 256);

struct Block {
  uint16_t scale;
  int8_t code[32];
};
using Head = std::array<Block, D / 32>;
static_assert(sizeof(Block) == Q8_BLOCK && sizeof(Head) == KV_HEAD_BYTES);

struct Activation {
  int8_t code[O];
  float scale[O / 32];
};
static_assert(sizeof(Activation) == O + O / 8);

double value(const Head &head, uint32_t d) {
  const auto &b = head[d / 32];
  return double(ggml_fp16_to_fp32(b.scale)) * b.code[d % 32];
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  auto split = lib.get(0, "qwen4exp", "attn_split");
  auto merge = lib.get(0, "qwen4exp", "attn_merge");
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  *plan = {};
  plan->nrows = 1;
  plan->rows[0].slot = 1;

  std::mt19937 rng(519);
  std::array<uint32_t, 2 * npp> table;
  std::iota(table.begin(), table.begin() + npp, 0u);
  std::copy_n(table.begin(), npp, table.begin() + npp);
  std::shuffle(table.begin() + npp, table.end(), rng);
  std::array<float, 2 * O> q;
  std::normal_distribution<float> normal;
  for (uint32_t i = 0; i < q.size(); ++i) q[i] = normal(rng) * (i % (2 * D) < D ? 1.f : 2.f);

  auto upload = [&](const void *src, size_t bytes) {
    void *dst = rt.alloc_device(0, bytes);
    list.copy(dst, src, bytes);
    return dst;
  };
  void *pt = upload(table.data(), sizeof(table)), *query = upload(q.data(), sizeof(q));
  // Keep the reference in sequence order. Only the device copies use physical pages.
  std::vector<Head> keys(npp * page * KV), values(keys.size()), pool(keys.size());
  auto cache = [&](std::vector<Head> &heads) {
    for (auto &head : heads)
      for (auto &b : head) {
        float scale = (8 + rng() % 13) / 1024.f;
        b.scale = ggml_fp32_to_fp16(rng() % 2 ? scale : -scale);
        for (auto &x : b.code) x = int(rng() % 256) - 128;
      }
    for (uint32_t p = 0; p < npp; ++p)
      std::copy_n(heads.data() + p * page * KV, page * KV, pool.data() + table[npp + p] * page * KV);
    void *dst = upload(pool.data(), pool.size() * sizeof(Head));
    list.synchronize();
    return dst;
  };
  void *kc = cache(keys), *vc = cache(values);
  std::array<uint32_t, Q_IDX_CELLS> cells{};
  void *selected = rt.alloc_device(0, sizeof(cells)), *count = rt.alloc_device(0, sizeof(uint32_t));
  void *part = rt.alloc_device(0, H * splits * (D + 2) * sizeof(float));
  void *out = rt.alloc_device(0, O * sizeof(float)), *oa = rt.alloc_device(0, sizeof(Activation));
  auto *y = static_cast<float *>(rt.alloc_host(O * sizeof(float)));
  auto *a = static_cast<Activation *>(rt.alloc_host(sizeof(Activation)));
  void *where = nullptr;
  auto decode = [&](ze::List &L) {
    L.launch(split, {query, kc, vc, pt, npp, H, KV, selected, count, plan, part, where}, KV, 1, splits, D);
    L.launch(merge, {query, H, count, plan, part, out, oa}, H, 1, 1, D);
  };
  for (uint32_t len : {34u, length}) {
    plan->rows[0].pos = len - 1;
    uint32_t n = 0;
    if (len <= cells.size()) {
      n = len;
      std::iota(cells.begin(), cells.begin() + n, 0u);
    } else {
      // idx_merge keeps two cells from the lowest ranked block and one from the unfinished page.
      std::vector<uint32_t> blocks(len / page);
      std::iota(blocks.begin(), blocks.end(), 0u);
      std::shuffle(blocks.begin(), blocks.end(), rng);
      blocks.resize(Q_IDX_BLOCKS + 1);
      uint32_t worst = blocks.back();
      std::sort(blocks.begin(), blocks.end());
      for (uint32_t b : blocks)
        for (uint32_t j = 0; j < (b == worst ? 2u : page); ++j) cells[n++] = page * b + j;
      cells[n++] = len - 1;
      EXPECT(n == cells.size(), "selected %u cells", n);
    }
    list.copy(selected, cells.data(), sizeof(cells));
    list.copy(count, &n, sizeof(n));
    decode(list);
    list.copy(y, out, O * sizeof(float));
    list.copy(a, oa, sizeof(Activation));
    list.synchronize();

    double worst = 0;
    std::vector<double> weights(n);
    for (uint32_t h = 0; h < H; ++h) {
      const float *qh = q.data() + h * 2 * D;
      uint32_t kv = h / (H / KV);
      for (uint32_t i = 0; i < n; ++i) {
        const Head &k = keys[cells[i] * KV + kv];
        double dot = 0;
        for (uint32_t d = 0; d < D; ++d) dot += qh[d] * value(k, d);
        weights[i] = dot / std::sqrt(double(D));
      }
      double mx = *std::max_element(weights.begin(), weights.end()), sum = 0;
      std::array<double, D> acc{};
      for (uint32_t i = 0; i < n; ++i) {
        double w = std::exp(weights[i] - mx);
        sum += w;
        const Head &v = values[cells[i] * KV + kv];
        for (uint32_t d = 0; d < D; ++d) acc[d] += w * value(v, d);
      }
      for (uint32_t d = 0; d < D; ++d) {
        double ref = acc[d] / sum / (1 + std::exp(-double(qh[D + d])));
        double err = std::abs(y[h * D + d] - ref);
        EXPECT(err <= 3e-6, "n=%u head=%u d=%u got %.9g expected %.9g", n, h, d, y[h * D + d], ref);
        worst = std::max(worst, err);
      }
    }
    for (uint32_t i = 0; i < O; i += 32) {
      double peak = 0;
      for (uint32_t j = i; j < i + 32; ++j) peak = std::max(peak, std::abs(double(y[j])));
      double scale = a->scale[i / 32];
      EXPECT(std::abs(scale * 127 - peak) <= 3e-7 * peak, "n=%u A8 scale at %u", n, i);
      for (uint32_t j = i; j < i + 32; ++j)
        EXPECT(std::abs(a->code[j] * scale - y[j]) <= 0.5001 * scale, "n=%u A8 code at %u", n, j);
    }
    std::printf("length=%u cells=%u max abs error %.3g\n", len, n, worst);
  }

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
  std::printf("attn_split + attn_merge cells=%zu warmup_ms=%.2f batches=%zu pairs/batch=%u "
              "us/pair min/median/max=%.3f/%.3f/%.3f\n",
              cells.size(), warmup * 1e3, times.size(), repeats, times.front(), times[times.size() / 2], times.back());
  rt.free(ts);
  rt.free(a);
  rt.free(y);
  for (void *p : {oa, out, part, count, selected, vc, kc, query, pt}) rt.free(p);
  rt.free(plan);
  return 0;
}
