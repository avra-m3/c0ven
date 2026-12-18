// CPU misses on original arena and disk planes. tools/check_nemochonk_cpu.py verifies full products
// and each projection with independently decoded weights.
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "activation.h"
#include "cpu/mxfp4.h"
#include "models/nemochonk/residency.h"
#include "quant.h"

namespace engine {
void bench_cpu(Pool &pool, const std::vector<ExpertWeights> &nano);
}

namespace {
using namespace engine;
using namespace engine::nemochonk;
using Path = std::filesystem::path;
constexpr uint32_t E = 768, F = 4096, bytes = 3342336;
constexpr ExpertShape shape{QT_MXFP4, QT_MXFP4, E, F};

void save(const Path &path, const void *p, size_t size) {
  std::ofstream f(path, std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f.write(static_cast<const char *>(p), size);
  f.close();
}

// Capture the actual A8 operands to separate activation noise from dot-product error.
std::vector<float> project(const Path &stem, const uint8_t *codes, const uint8_t *scales,
                           const float *x, uint32_t n, uint32_t k, uint32_t tokens) {
  const size_t stride = k / 32 * 36;
  std::vector<uint8_t> q(stride * tokens);
  const void *a[4];
  for (uint32_t t = 0; t < tokens; ++t) {
    auto *p = q.data() + t * stride;
    mxfp4_quantize(x + t * k, p, k);
    a[t] = p;
  }
  std::vector<float> y(n * tokens);
  for (size_t r = 0; r < n; ++r) {
    float v[4];
    mxfp4_dot(k, codes + r * k / 2, scales + r * k / 32, a, tokens, v);
    for (uint32_t t = 0; t < tokens; ++t) y[t * n + r] = v[t];
  }
  save(stem.string() + ".q", q.data(), q.size());
  save(stem.string() + ".y", y.data(), y.size() * sizeof(float));
  return y;
}

void verify(Pool &pool, const Path &out, const std::vector<ExpertWeights> &sample) {
  CpuExperts cpu(pool);
  std::array<float, 4 * E> x{};
  std::ifstream file(out.parent_path() / "x", std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(x.data()), sizeof(x))) throw std::runtime_error("missing inputs");
  for (uint32_t tokens = 1; tokens <= 4; ++tokens) {
    std::vector<CpuExperts::Job> mixed;
    for (size_t i = 0; i < sample.size(); ++i) {
      const auto &e = sample[i];
      const auto stem = (out / (std::to_string(tokens) + "-" + std::to_string(i))).string();
      auto h = project(stem + ".w1", e.gate, e.gate_scales, x.data(), F, E, tokens);
      for (auto &v : h) v = softcapped_relu2(v);
      save(stem + ".hidden", h.data(), h.size() * sizeof(float));
      auto expected = project(stem + ".w2", e.down, e.down_scales, h.data(), E, F, tokens);
      std::vector<float> y(tokens * E);
      std::vector<CpuExperts::Job> jobs;
      for (uint32_t t = 0; t < tokens; ++t) {
        jobs.push_back({e, t, 1});
        mixed.push_back({e, t, float(i + 1) / 10});
      }
      cpu.compute_many(shape, jobs, tokens, x.data(), E, y.data(), E);
      if (y != expected) throw std::runtime_error("shared miss path differs from captured products");
      save(stem + ".out", y.data(), y.size() * sizeof(float));
    }
    std::vector<float> y(tokens * E);
    cpu.compute_many(shape, mixed, tokens, x.data(), E, y.data(), E);
    save(out / (std::to_string(tokens) + ".mix"), y.data(), y.size() * sizeof(float));
  }
  std::cout << "shared miss path threads=" << pool.size() << " widths=1..4 single and mixed complete\n";
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc != 7) throw std::invalid_argument("use tools/check_nemochonk_cpu.py");
  const auto weights = load_weights(argv[1]);
  const Path out = argv[2];
  const uint32_t layer = std::stoul(argv[3]), first = std::stoul(argv[4]), disk = std::stoul(argv[5]);
  const uint32_t threads = std::stoul(argv[6]);
  if (!threads || first >= 512 || disk > 510 || first + 64 > disk) throw std::invalid_argument("invalid plan");
  DirectReader reader(weights.paths);
  DiskBacking backing(reader, 10, bytes + 4 * DirectReader::kAlign);
  cpu::Arena arena(1ull << 30, cpu::Arena::Policy::thp, 1ull << 30);
  std::vector<ExpertWeights> bank;
  for (uint32_t id = first; id < first + 64; ++id) {
    ResidentExpert e{layer, id, Tier::host, arena.allocate(bytes), expert_spans(weights, layer, id)};
    auto lease = backing.acquire(e.spans);
    auto *dst = e.data;
    for (int j = 0; j < 4; ++j) {
      const auto p = lease.part(j);
      std::memcpy(dst, p.data(), p.size());
      dst += p.size();
    }
    bank.push_back(e.cpu_weights());
  }
  arena.settle();
  std::array<ResidentExpert, 2> misses;
  std::vector<std::vector<DiskSpan>> requests;
  for (uint32_t i = 0; i < misses.size(); ++i) {
    auto &e = misses[i];
    e = {layer, disk + i, Tier::disk, nullptr, expert_spans(weights, layer, disk + i)};
    requests.emplace_back(e.spans.begin(), e.spans.end());
  }
  auto batch = backing.prefetch(std::move(requests)).get();
  std::vector<ExpertWeights> sample{bank[0], bank[1], misses[0].cpu_weights(&batch.leases.at(0)),
                                    misses[1].cpu_weights(&batch.leases.at(1))};
  for (unsigned n : {1u, threads}) {
    Pool pool(n - 1);
    auto folder = out / std::to_string(n);
    if (!std::filesystem::create_directory(folder)) throw std::runtime_error("expected fresh output directory");
    verify(pool, folder, sample);
    bench_cpu(pool, bank);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "CPU expert check failed: " << e.what() << '\n';
  return 1;
}
