// One real Nano layer, grouped by assignment for decode and gathered by expert for prompt.
// Transfers, routing and the independent NumPy verification are outside the device timestamps.
#include "nemochonk_products.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "moe_tile.h"
#include "nemochonk_time.h"

namespace engine::nemochonk {

double time_product(ze::Runtime &rt, uint32_t tokens, const std::function<void(ze::List &)> &launch) {
  const auto &card = rt.cards()[0];
  const unsigned repeats = tokens == 512 ? 4 : 64;
  auto *ts = static_cast<uint64_t *>(rt.alloc_host(2 * sizeof(uint64_t)));
  std::array<double, 9> times;
  double warmup = 0;
  unsigned batches = 0;
  {
    ze::List list(rt, 0, ze::List::regular);
    list.timestamp(ts);
    list.barrier();
    for (unsigned i = 0; i < repeats; ++i) launch(list);
    list.barrier();
    list.timestamp(ts + 1);
    list.close();
    auto run = [&] {
      list.execute();
      list.synchronize();
      const auto ticks = (ts[1] - ts[0]) & card.timestamp_mask;
      if (!ticks || !card.timer_hz) throw std::runtime_error("invalid device timestamps");
      return double(ticks) / card.timer_hz;
    };
    // Warm by device time: the card drops clocks during host-side staging.
    while (warmup < 0.2) {
      warmup += run();
      ++batches;
    }
    for (auto &t : times) t = run() / repeats;
  }
  rt.free(ts);
  std::sort(times.begin(), times.end());
  std::cout << "device batches=9 warmup_ms=" << warmup * 1e3 << " warmup_batches=" << batches
            << " launches/batch=" << repeats << " us/launch min/median/max="
            << times.front() * 1e6 << '/' << times[4] * 1e6 << '/' << times.back() * 1e6 << '\n';
  return times[4];
}

namespace {
constexpr uint64_t slot = 3342336;
constexpr uint32_t experts = 512, used = 10, sets = 8;
using Path = std::filesystem::path;

template <typename T>
std::vector<T> read(const Path &path, size_t count) {
  std::vector<T> data(count);
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char *>(data.data()), count * sizeof(T)) || f.peek() != EOF)
    throw std::runtime_error("invalid input: " + path.string());
  return data;
}

// One packed layer fits the plan's host staging allowance. Release the checkpoint before creating
// the benchmark cache so that the same device reserve applies to both phases.
uint8_t *stage(ze::Runtime &rt, std::unique_ptr<Residency> load) {
  std::vector<uint8_t> packed(slot * experts);
  ze::List copy(rt, 0, ze::List::immediate);
  std::array<uint32_t, 3> counts{};
  std::vector<std::vector<DiskSpan>> spans;
  std::vector<uint32_t> ids;
  auto drain = [&] {
    auto batch = load->backing().prefetch(std::move(spans)).get();
    for (size_t i = 0; i < ids.size(); ++i) {
      auto *dst = packed.data() + ids[i] * slot;
      size_t offset = 0;
      for (unsigned j = 0; j < 4; ++j) {
        const auto part = batch.leases.at(i).part(j);
        if (part.size() > slot - offset) throw std::runtime_error("oversized expert");
        std::memcpy(dst + offset, part.data(), part.size());
        offset += part.size();
      }
      if (offset != slot) throw std::runtime_error("short expert");
    }
    ids.clear();
    spans.clear();
  };
  const auto layer = load->experts.front().layer;
  for (const auto &e : load->experts) {
    if (e.layer != layer) continue;
    ++counts.at(size_t(e.tier));
    auto *dst = packed.data() + e.id * slot;
    if (e.tier == Tier::gpu) {
      copy.copy(dst, e.data, slot);
      copy.synchronize();
    } else if (e.tier == Tier::host) {
      std::memcpy(dst, e.data, slot);
    } else {
      ids.push_back(e.id);
      spans.emplace_back(e.spans.begin(), e.spans.end());
      if (ids.size() == used) drain();
    }
  }
  if (!ids.empty()) drain();
  std::cout << "staged layer=" << layer << " gpu/host/disk=" << counts[0] << '/' << counts[1] << '/' << counts[2]
            << " packed_B=" << packed.size() << '\n';
  load.reset();
  auto *cache = static_cast<uint8_t *>(rt.alloc_device(0, packed.size()));
  for (uint32_t i = 0; i < experts; i += 8) {
    copy.copy(cache + i * slot, packed.data() + i * slot, 8 * slot);
    copy.synchronize();
  }
  return cache;
}

void nano(ze::Runtime &rt, ze::Module &module, uint8_t *cache, const Path &out, uint32_t tokens,
          const std::vector<uint32_t> &routes) {
  const bool prompt = tokens == 512;
  std::vector<MoeTile> tiles;
  std::vector<MoeGroup> groups;
  if (prompt) {
    std::array<uint32_t, experts> counts{};
    for (auto id : routes) ++counts.at(id);
    uint32_t start = 0;
    for (uint32_t id = 0; id < experts; ++id) {
      while (counts[id]) {
        auto count = std::min<uint32_t>(counts[id], MOE_TILE);
        tiles.push_back({id, id, start, count});
        start += count;
        counts[id] -= count;
      }
    }
  } else {
    for (uint32_t s = 0; s < sets; ++s) {
      for (uint32_t i = 0; i < used; ++i) {
        MoeGroup g{};
        g.slot = int32_t(routes.at(s * tokens * used + i));
        g.n = tokens;
        for (uint32_t j = 0; j < tokens; ++j) {
          g.asg[j] = (s * tokens + j) * used + i;
          if (routes.at(g.asg[j]) != uint32_t(g.slot) || uint32_t(g.slot) >= experts)
            throw std::runtime_error("invalid decode group");
        }
        groups.push_back(g);
      }
    }
  }
  const uint32_t count = prompt ? uint32_t(tiles.size()) : used;
  const size_t bytes = prompt ? tiles.size() * sizeof(MoeTile) : groups.size() * sizeof(MoeGroup);
  auto *records = static_cast<uint8_t *>(rt.alloc_device(0, bytes));
  auto *num = rt.alloc_device(0, sizeof(count));
  ze::List copy(rt, 0, ze::List::immediate);
  copy.copy(num, &count, sizeof(count));
  copy.copy(records, prompt ? static_cast<const void *>(tiles.data()) : groups.data(), bytes);
  copy.synchronize();
  const auto kernel = module.kernel(prompt ? "moe_mxfp4_t" : "moe_mxfp4_g");
  for (uint32_t w : {1u, 2u}) {
    const auto stem = out / (std::to_string(tokens) + ".w" + std::to_string(w));
    const uint32_t n = w == 1 ? 4096 : 768, k = w == 1 ? 768 : 4096;
    const uint64_t offset = (w - 1) * (slot / 2);
    auto x = read<uint16_t>(stem.string() + ".x", routes.size() * k);
    std::vector<float> y(routes.size() * n);
    auto *dx = rt.alloc_device(0, x.size() * sizeof(uint16_t));
    auto *dy = rt.alloc_device(0, y.size() * sizeof(float));
    copy.copy(dx, x.data(), x.size() * sizeof(uint16_t));
    const uint32_t nan = 0x7fc00000;
    copy.fill(dy, &nan, sizeof(nan), y.size() * sizeof(float));
    copy.synchronize();
    uint32_t turn = 0;
    const double sec = time_product(rt, tokens, [&](ze::List &list) {
      const auto *batch = records + (prompt ? 0 : (turn++ % sets) * used * sizeof(MoeGroup));
      list.launch(kernel, {cache, slot, offset, batch, num, n, k, dx, dy}, n / (prompt ? 64 : MOE_WG_ROWS), count, 1,
                  prompt ? 64 : 128);
    });
    std::cout << "MXFP4 w" << w << " tokens=" << tokens << " groups_or_tiles=" << count << " us=" << sec * 1e6
              << " weight_B=" << count * slot / 2 << " GB/s=" << count * slot / 2 / sec / 1e9
              << " TFLOP/s=" << 2.0 * tokens * used * n * k / sec / 1e12 << '\n';
    copy.copy(y.data(), dy, y.size() * sizeof(float));
    copy.synchronize();
    std::ofstream file(stem.string() + ".y", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char *>(y.data()), y.size() * sizeof(float));
    file.close();
    rt.free(dx);
    rt.free(dy);
  }
  rt.free(records);
  rt.free(num);
}
}  // namespace

void products(ze::Runtime &rt, std::unique_ptr<Residency> load, const Path &out) {
  auto *cache = stage(rt, std::move(load));
  ze::Module module(rt, 0, ENGINE_KERNEL_DIR "/" + rt.cards()[0].ip() + "/moe_mxfp4.bin");
  for (uint32_t tokens : {1u, 4u, 512u}) {
    const auto routes = read<uint32_t>(out / (std::to_string(tokens) + ".routes"),
                                       tokens * used * (tokens == 512 ? 1 : sets));
    nano(rt, module, cache, out, tokens, routes);
  }
  rt.free(cache);
  for (uint32_t tokens : {1u, 4u, 512u}) {
    auto routes = read<uint32_t>(out / (std::to_string(tokens) + ".routes"),
                                 tokens * used * (tokens == 512 ? 1 : sets));
    routes.resize(tokens * used);
    bench_qwen(rt, routes, tokens);
  }
}
}  // namespace engine::nemochonk
