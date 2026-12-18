// CPU expert latency and streaming reads over the same Nano arena.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "cpu/experts.h"
#include "load/gguf.h"
#include "quant.h"
#include "test_util.h"

namespace engine {
namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kExperts = 64, kNanoBytes = 3342336;
constexpr ExpertShape kNano{QT_MXFP4, QT_MXFP4, 768, 4096};
constexpr ExpertShape kQwen{QT_IQ3_S, QT_IQ4_NL, 2560, 640};

double median(std::vector<double> &us) {
  std::sort(us.begin(), us.end());
  return (us[(us.size() - 1) / 2] + us[us.size() / 2]) * 0.5;
}

void read_arena(Pool &pool, const std::vector<ExpertWeights> &nano) {
  constexpr size_t chunk = 65536, parts = kNanoBytes / chunk;
  static_assert(kNanoBytes % chunk == 0);
  constexpr int warmup = 2, calls = 15;
  std::vector<uint64_t> sums(parts * kExperts);
  std::vector<double> us;
  uint64_t checksum = 0;
  for (int i = -warmup; i < calls; ++i) {
    const auto start = Clock::now();
    pool.run(sums.size(), [&](uint64_t j) {
      const auto *p = nano[j / parts].gate + (j % parts) * chunk;
      uint64_t sum = 0;
      for (size_t b = 0; b < chunk; b += sizeof(uint64_t)) {
        uint64_t word;
        std::memcpy(&word, p + b, sizeof(word));
        sum += word;
      }
      sums[j] = sum;
    });
    const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    if (i >= 0) us.push_back(elapsed);
    for (auto sum : sums) checksum += sum;
  }
  const double time = median(us);
  std::printf("cpu read threads=%u bytes=%zu warmup=%d calls=%d median_us/call=%.3f GB/s=%.3f checksum=%llu\n",
              pool.size(), kNanoBytes * kExperts, warmup, calls, time, kNanoBytes * kExperts / (1000 * time),
              static_cast<unsigned long long>(checksum));
}

void measure(Pool &pool, const char *name, ExpertShape shape, const std::vector<ExpertWeights> &weights,
             size_t bytes, uint32_t tokens, uint32_t distinct) {
  CpuExperts cpu(pool);
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  const uint32_t width = shape.n_embd;
  std::vector<float> x(width * tokens), y(x.size());
  for (auto &v : x) v = normal(rng);
  std::vector<CpuExperts::Job> jobs(tokens * distinct);
  const size_t warmup = (kExperts + distinct - 1) / distinct, calls = 128;
  std::vector<double> us;
  double checksum = 0;
  for (size_t i = 0; i < warmup + calls; ++i) {
    for (uint32_t e = 0; e < distinct; ++e)
      for (uint32_t t = 0; t < tokens; ++t)
        jobs[e * tokens + t] = {weights[(i * distinct + e) % kExperts], t, 1.0f / distinct};
    const auto start = Clock::now();
    cpu.compute_many(shape, jobs, tokens, x.data(), width, y.data(), width);
    const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    if (i >= warmup) us.push_back(elapsed);
    for (uint32_t t = 0; t < tokens; ++t) {
      double norm = 0;
      for (uint32_t j = 0; j < width; ++j) norm += std::abs(y[t * width + j]);
      if (!std::isfinite(norm) || norm == 0) throw std::runtime_error("invalid CPU expert output");
      checksum += norm;
    }
  }
  const double time = median(us);
  std::printf("cpu %s threads=%u tokens=%u distinct=%u bytes/expert=%zu warmup=%zu calls=%zu "
              "median_us/call=%.3f median_us/expert=%.3f effective_GB/s=%.3f checksum=%.9g\n",
              name, pool.size(), tokens, distinct, bytes, warmup, calls, time, time / distinct,
              bytes * distinct / (1000 * time), checksum);
}
}  // namespace

void bench_cpu(Pool &pool, const std::vector<ExpertWeights> &nano) {
  if (nano.size() != kExperts) throw std::invalid_argument("expected 64 Nano experts");
  read_arena(pool, nano);
  for (uint32_t tokens : {1, 4}) measure(pool, "Nano-MXFP4", kNano, nano, kNanoBytes, tokens, 1);
  for (uint32_t n : {7, 8}) measure(pool, "Nano-MXFP4", kNano, nano, kNanoBytes, 1, n);

  GgufModel model(test::model_path());
  const auto &gate = model.tensor("blk.45.ffn_gate_exps.weight");
  const auto &up = model.tensor("blk.45.ffn_up_exps.weight");
  const auto &down = model.tensor("blk.45.ffn_down_exps.weight");
  if (gate.type != kQwen.gate_type || up.type != gate.type || down.type != kQwen.down_type ||
      gate.shape != std::vector<uint64_t>{2560, 640, 512} || up.shape != gate.shape ||
      down.shape != std::vector<uint64_t>{640, 2560, 512})
    throw std::runtime_error("expected Qwen IQ3_S layer 45");
  const auto g = gate.bytes / 512, d = down.bytes / 512;
  std::vector<ExpertWeights> qwen;
  for (size_t i = 0; i < kExperts; ++i)
    qwen.push_back({gate.data + i * g, up.data + i * g, down.data + i * d});
  for (uint32_t tokens : {1, 4})
    measure(pool, "Qwen-IQ3_S+IQ4_NL", kQwen, qwen, 2 * g + d, tokens, 1);
}
}  // namespace engine
