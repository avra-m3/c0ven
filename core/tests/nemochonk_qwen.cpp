#include "nemochonk_time.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "load/runs.h"
#include "moe_tile.h"
#include "ze/library.h"

namespace engine::nemochonk {

void bench_qwen(ze::Runtime &rt, const std::vector<uint32_t> &routes, uint32_t tokens) {
  // IQ4_XS has grouped gate/up only. IQ4_NL has both down products.
  constexpr uint32_t type = QT_IQ4_NL, N = 768, K = 4096, experts = 512, per = 10, sets = 8;
  const uint32_t bpr = K / quant_block_values(type), stride = K + K / 8;
  const uint64_t slot_bytes = runs_bytes(type, N * bpr), down_off = 0;
  const bool prefill = tokens == 512;
  if ((!prefill && tokens != 1 && tokens != 4) || routes.size() != tokens * per)
    throw std::invalid_argument("invalid Qwen route shape");

  std::array<uint32_t, experts> counts{};
  for (auto e : routes) counts.at(e)++;
  std::vector<MoeTile> tiles;
  std::vector<MoeGroup> groups;
  if (prefill) {
    // Generate activations directly in gathered order.
    uint32_t start = 0;
    for (uint32_t e = 0; e < experts; e++) {
      while (counts[e]) {
        uint32_t n = std::min<uint32_t>(counts[e], MOE_TILE);
        tiles.push_back({e, e, start, n});
        counts[e] -= n;
        start += n;
      }
    }
  } else {
    std::array<uint32_t, experts> index{};
    index.fill(per);
    for (uint32_t a = 0; a < routes.size(); a++) {
      auto &i = index[routes[a]];
      if (i == per) {
        if (groups.size() == per) throw std::invalid_argument("decode experts differ across tokens");
        i = static_cast<uint32_t>(groups.size());
        groups.push_back({static_cast<int32_t>(i), 0, {}});
      }
      auto &g = groups[i];
      if (g.n != a / per) throw std::invalid_argument("repeated or missing decode expert");
      g.asg[g.n++] = a;
    }
  }
  const uint32_t jobs = static_cast<uint32_t>(prefill ? tiles.size() : groups.size());
  const uint32_t slots = prefill ? experts : per * sets;
  const size_t outputs = routes.size() * N;
  const size_t out_bytes = outputs * (prefill ? sizeof(uint16_t) : sizeof(float));
  auto release = [&rt](void *p) { rt.free(p); };
  auto alloc = [&](size_t bytes) {
    return std::unique_ptr<uint8_t, decltype(release)>(static_cast<uint8_t *>(rt.alloc_device(0, bytes)), release);
  };
  auto cache = alloc(slots * slot_bytes);
  auto plan = alloc(jobs * (prefill ? sizeof(MoeTile) : sizeof(MoeGroup)));
  auto count = alloc(sizeof(jobs));
  auto grids = alloc(QGRID_BYTES);
  auto act = alloc(routes.size() * (prefill ? 2 * K : stride));
  auto out = alloc(out_bytes);
  ze::Library lib(rt);
  ze::List copy(rt, 0, ze::List::immediate);
  std::mt19937 rng(4321);
  std::vector<uint8_t> blocks(slot_bytes), packed(slot_bytes);
  const auto block_bytes = quant_block_bytes(type);
  for (uint32_t s = 0; s < slots; s++) {
    // Positive codebook entries and scales make every output nonzero. Each slot has its own fp16 scale.
    const uint16_t scale = 0x1400 + s;  // [2^-10, 1.5 * 2^-10)
    for (size_t b = 0; b < blocks.size(); b += block_bytes) {
      std::memcpy(blocks.data() + b, &scale, sizeof(scale));
      for (size_t i = 2; i < block_bytes; i += 4) {
        uint32_t codes = 0x88888888u | (rng() & 0x77777777u);
        std::memcpy(blocks.data() + b + i, &codes, sizeof(codes));
      }
    }
    to_runs(type, {{blocks.data(), bpr * block_bytes, 0, N, 0, bpr}}, packed.data());
    copy.copy(cache.get() + s * slot_bytes, packed.data(), slot_bytes);
    copy.synchronize();
  }
  copy.copy(count.get(), &jobs, sizeof(jobs));
  copy.copy(grids.get(), codebooks().data(), QGRID_BYTES);
  const uint32_t zero = 0;
  copy.fill(out.get(), &zero, sizeof(zero), out_bytes);
  double seconds;
  if (prefill) {
    std::vector<uint16_t> h(routes.size() * K);
    for (auto &x : h) x = 0x2c00 + (rng() & 1023);  // fp16 in [1/16, 1/8)
    copy.copy(plan.get(), tiles.data(), jobs * sizeof(MoeTile));
    copy.copy(act.get(), h.data(), h.size() * sizeof(uint16_t));
    copy.synchronize();
    auto kernel = lib.get(0, "qgemm_iq4_nl", "moe_down_t");
    seconds = time_product(rt, tokens, [&](ze::List &L) {
      L.launch(kernel, {cache.get(), slot_bytes, down_off, plan.get(), count.get(), N, bpr, zero, act.get(), K,
                        out.get(), grids.get()}, N / 64, jobs, 1, 64);
    });
    std::vector<uint16_t> y(outputs);
    copy.copy(y.data(), out.get(), out_bytes);
    copy.synchronize();
    for (auto x : y)
      if (!(x & 0x7fff) || (x & 0x7c00) == 0x7c00) throw std::runtime_error("invalid Qwen moe_down_t output");
  } else {
    std::vector<uint8_t> h(routes.size() * stride);
    const float scale = 1.0f / 1024;
    for (size_t a = 0; a < routes.size(); a++) {
      auto *row = h.data() + a * stride;
      for (uint32_t i = 0; i < K; i++) row[i] = i % 32 ? 64 + (rng() & 63) : 127;
      for (uint32_t u = 0; u < K / 32; u++) std::memcpy(row + K + 4 * u, &scale, sizeof(scale));
    }
    copy.copy(plan.get(), groups.data(), jobs * sizeof(MoeGroup));
    copy.copy(act.get(), h.data(), h.size());
    copy.synchronize();
    auto kernel = lib.get(0, "moe_iq4_nl_g" + std::to_string(tokens), "moe_down_g");
    const uint32_t lx = 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(type, tokens);
    uint32_t next = 0;
    seconds = time_product(rt, tokens, [&](ze::List &L) {
      auto *base = cache.get() + (next++ % sets) * per * slot_bytes;
      L.launch(kernel, {base, slot_bytes, plan.get(), count.get(), N, bpr, down_off, act.get(), K, stride, out.get(),
                        grids.get()}, N / MOE_WG_ROWS, jobs, 1, lx);
    });
    std::vector<float> y(outputs);
    copy.copy(y.data(), out.get(), out_bytes);
    copy.synchronize();
    for (auto x : y)
      if (!std::isfinite(x) || x == 0) throw std::runtime_error("invalid Qwen moe_down_g output");
  }
  const uint64_t bytes = jobs * slot_bytes;
  std::printf("Qwen qtype=IQ4_NL tokens=%u %s=%u logical_weight_bytes=%llu us=%.3f GB/s=%.3f useful_TFLOP/s=%.3f\n",
              tokens, prefill ? "tiles" : "groups", jobs, static_cast<unsigned long long>(bytes), seconds * 1e6,
              bytes / seconds * 1e-9, 2.0 * N * K * routes.size() / seconds * 1e-12);
}

}  // namespace engine::nemochonk
