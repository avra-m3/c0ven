// One real Nano layer, grouped by assignment for decode and gathered by expert for prompt.
// Transfers, routing and the independent NumPy verification are outside the device timestamps.
#include "nemochonk_products.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "moe_tile.h"
#include "nemochonk_time.h"
#include "ze/library.h"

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

template <typename T>
void write(const Path &path, const std::vector<T> &data) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
  file.close();
}

// Isolate small E8M0 exponents that could disappear under larger terms in a real dot product.
void check_scales(ze::Runtime &rt, ze::Library &lib) {
  constexpr uint32_t n = 64, k = 32, bpr = 1, stride = 36, count = 1;
  constexpr uint64_t bytes = n * 17, offset = 0;
  std::array<uint8_t, bytes> w{};
  std::array<float, n> y{};
  for (uint32_t i = 0; i < n; ++i) {
    w[i * 16] = 0xd7;  // +6, -3
    w[16 * n + i] = 77 + i % 46;
  }
  std::array<uint8_t, stride> a{};
  a[0] = 127;
  a[1] = 64;
  const float scale = 0.125f;
  std::memcpy(a.data() + k, &scale, sizeof(scale));
  const MoeGroup group{0, 1, {0}};
  auto *cache = rt.alloc_device(0, bytes);
  auto *act = rt.alloc_device(0, stride);
  auto *out = rt.alloc_device(0, sizeof(y));
  auto *groups = rt.alloc_device(0, sizeof(group));
  auto *num = rt.alloc_device(0, sizeof(count));
  const void *grids = nullptr;
  ze::List list(rt, 0, ze::List::immediate);
  list.copy(cache, w.data(), bytes);
  list.copy(act, a.data(), stride);
  list.copy(groups, &group, sizeof(group));
  list.copy(num, &count, sizeof(count));
  constexpr uint32_t lx = 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, 1);
  list.launch(lib.get(0, "moe_mxfp4_g1", "moe_down_g"),
              {cache, bytes, groups, num, n, bpr, offset, act, k, stride, out, grids}, n / MOE_WG_ROWS, 1, 1, lx);
  list.copy(y.data(), out, sizeof(y));
  list.synchronize();
  for (uint32_t i = 0; i < n; ++i)
    if (y[i] != std::ldexp((6 * 127 - 3 * 64) * scale, int(w[16 * n + i]) - 127))
      throw std::runtime_error("incorrect MXFP4 A8 exponent or nibble order");
  for (auto *p : {cache, act, out, groups, num}) rt.free(p);
  std::cout << "A8 isolated E8M0 codes=77..122 exact\n";
}

void nano(ze::Runtime &rt, ze::Library &lib, uint8_t *cache, const Path &out, uint32_t tokens,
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
  const auto kernel = lib.get(0, "moe_mxfp4", prompt ? "moe_mxfp4_t" : "moe_mxfp4_g");
  const uint32_t rows = uint32_t(routes.size()), mode = prompt ? 1 : 0;
  const auto chain = (out / (std::to_string(tokens) + ".chain")).string();
  void *w1 = nullptr;
  auto activate = [&](void *dst) {
    copy.launch(lib.get(0, "ffn_bf16", "ffn_activate"), {w1, dst, mode}, rows * 4096 / 128, 1, 1, 128);
  };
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
    auto product = [&](ze::List &list) {
      const auto *batch = records + (prompt ? 0 : (turn++ % sets) * used * sizeof(MoeGroup));
      list.launch(kernel, {cache, slot, offset, batch, num, n, k, dx, dy}, n / (prompt ? 64 : MOE_WG_ROWS), count, 1,
                  prompt ? 64 : 128);
    };
    const double sec = time_product(rt, tokens, product);
    std::cout << "MXFP4 w" << w << " tokens=" << tokens << " groups_or_tiles=" << count << " us=" << sec * 1e6
              << " weight_B=" << count * slot / 2 << " GB/s=" << count * slot / 2 / sec / 1e9
              << " TFLOP/s=" << 2.0 * tokens * used * n * k / sec / 1e12 << '\n';
    copy.copy(y.data(), dy, y.size() * sizeof(float));
    copy.synchronize();
    write(stem.string() + ".y", y);
    if (prompt && w == 2) {
      copy.fill(dy, &nan, sizeof(nan), y.size() * sizeof(float));
      activate(dx);
      product(copy);
      copy.synchronize();
    }
    rt.free(dx);
    if (!prompt) {
      // Both projections are single matrices. Qwen's gate/up also applies SwiGLU.
      const auto down = lib.get(0, "moe_mxfp4_g" + std::to_string(tokens), "moe_down_g");
      const uint32_t stride = k + k / 8, bpr = k / 32;
      auto fp = read<float>(stem.string() + ".f32", rows * k);
      auto *src = rt.alloc_device(0, fp.size() * sizeof(float));
      auto *act = rt.alloc_device(0, rows * stride);
      copy.copy(src, fp.data(), fp.size() * sizeof(float));
      auto quantize = [&] {
        copy.launch(lib.get(0, "common", "quantize_a8"), {src, k, k, rows, act}, (rows * bpr + 3) / 4, 1, 1, 64);
      };
      quantize();
      std::vector<uint8_t> a8(rows * stride);
      copy.copy(a8.data(), act, a8.size());
      copy.fill(dy, &nan, sizeof(nan), y.size() * sizeof(float));
      copy.synchronize();
      write(stem.string() + ".a8", a8);
      const uint32_t lx = 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, tokens);
      const void *grids = nullptr;  // MXFP4's table is part of the kernel.
      turn = 0;
      auto a8_product = [&](ze::List &list) {
        const auto *batch = records + (turn++ % sets) * used * sizeof(MoeGroup);
        list.launch(down, {cache, slot, batch, num, n, bpr, offset, act, k, stride, dy, grids},
                    n / MOE_WG_ROWS, count, 1, lx);
      };
      const double elapsed = time_product(rt, tokens, a8_product);
      std::cout << "MXFP4-A8 w" << w << " tokens=" << tokens << " groups=" << count << " us=" << elapsed * 1e6
                << " weight_B=" << count * slot / 2 << " GB/s=" << count * slot / 2 / elapsed / 1e9 << '\n';
      copy.copy(y.data(), dy, y.size() * sizeof(float));
      copy.synchronize();
      write(stem.string() + ".a8.y", y);
      if (w == 2) {
        copy.fill(dy, &nan, sizeof(nan), y.size() * sizeof(float));
        activate(src);
        quantize();
        turn = 0;
        for (uint32_t s = 0; s < sets; ++s) a8_product(copy);
        copy.copy(fp.data(), src, fp.size() * sizeof(float));
        copy.copy(a8.data(), act, a8.size());
        copy.synchronize();
        write(chain + ".f32", fp);
        write(chain + ".a8", a8);
      }
      rt.free(src);
      rt.free(act);
    }
    if (w == 1) {
      // The final timed product leaves all assignments on device, including all eight decode sets.
      w1 = dy;
    } else {
      copy.copy(y.data(), dy, y.size() * sizeof(float));
      copy.synchronize();
      write(chain + ".y", y);
      rt.free(w1);
      rt.free(dy);
    }
  }
  rt.free(records);
  rt.free(num);
}
}  // namespace

void products(ze::Runtime &rt, std::unique_ptr<Residency> load, const Path &out) {
  auto *cache = stage(rt, std::move(load));
  ze::Library lib(rt);
  check_scales(rt, lib);
  constexpr uint32_t widths[] = {1, 2, 3, 4, 512};
  for (uint32_t tokens : widths) {
    const auto routes = read<uint32_t>(out / (std::to_string(tokens) + ".routes"),
                                       tokens * used * (tokens == 512 ? 1 : sets));
    nano(rt, lib, cache, out, tokens, routes);
  }
  rt.free(cache);
  for (uint32_t tokens : widths) {
    auto routes = read<uint32_t>(out / (std::to_string(tokens) + ".routes"),
                                 tokens * used * (tokens == 512 ? 1 : sets));
    routes.resize(tokens * used);
    bench_qwen(rt, routes, tokens);
  }
}
}  // namespace engine::nemochonk
