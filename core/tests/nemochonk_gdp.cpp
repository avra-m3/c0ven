// Replay normalized inputs twice: isolated from HF state and chained on device.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/gdp.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  if (argc != 4) throw std::invalid_argument("expected model, fixture and output directories");
  SafetensorsSource source(argv[1]);
  const auto weights = load_weights(source);
  const auto pattern = source.params.at("hybrid_layer_pattern").get<std::string>();
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  std::ifstream in(std::filesystem::path(argv[2]) / "input.bin", std::ios::binary);
  std::ofstream out(std::filesystem::path(argv[3]) / "output.bin", std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  GDP gdp{lib, trunk, 0};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t capacity = 32, E = GDP::E, C = GDP::C, V = GDP::V, H = GDP::heads;
  std::vector<void *> allocations;
  auto alloc = [&](size_t bytes) {
    allocations.push_back(rt.alloc_device(0, bytes));
    return allocations.back();
  };
  auto f32 = [&](size_t n) { return static_cast<float *>(alloc(n * 4)); };
  auto bf16 = [&](size_t n) { return static_cast<uint16_t *>(alloc(n * 2)); };
  GDP::Scratch scratch{f32(capacity * C), f32(capacity * V), f32(capacity * H), f32(capacity * H * GDP::updates),
                       f32(capacity * C), f32(capacity * H * (1 + GDP::updates)), f32(capacity * V), f32(capacity * E),
                       bf16(capacity * C), bf16(capacity * V)};
  auto *input = bf16(capacity * E), *output = bf16(capacity * E);
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  auto *counts = static_cast<uint32_t *>(rt.alloc_host(capacity / 8 * 4));
  *pp = {27, 0, 0, 0};
  GDP::Cache caches[2];
  for (auto &cache : caches) cache = {bf16(3 * C), f32(GDP::state_size)};
  auto *oldest = bf16(C);
  std::vector<char> stage(capacity * C * 2);
  auto upload = [&](void *dst, size_t bytes) {
    in.read(stage.data(), bytes);
    list.copy(dst, stage.data(), bytes);
    list.synchronize();
  };
  auto save = [&](const void *src, size_t bytes) {
    list.copy(stage.data(), src, bytes);
    list.synchronize();
    out.write(stage.data(), bytes);
  };
  uint32_t zero = 0, layers = 0;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != 'M') continue;
    ++layers;
    for (uint32_t step = 0; step < 8; ++step) {
      const auto rows = step ? 1u : pp->n;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      upload(input, rows * E * 2);
      for (auto &cache : caches) {
        if (!step) {
          list.fill(cache.history, &zero, 4, 3 * C * 2);
          list.fill(cache.state, &zero, 4, GDP::state_size * 4);
        } else {
          if (&cache == caches) {
            // HF stores four samples. Only the last three enter the next convolution.
            in.ignore(C * 2);
            upload(cache.history, 3 * C * 2);
            upload(cache.state, GDP::state_size * 4);
          }
          list.copy(oldest, cache.history, C * 2);
        }
        gdp.record(list, i, rows, counts, step ? nullptr : pp, input, cache, scratch, output);
        save(output, rows * E * 2);
        save(step ? oldest : scratch.projected + (rows - 4) * C, C * 2);
        save(cache.history, 3 * C * 2);
        save(cache.state, GDP::state_size * 4);
        save(scratch.gated, rows * V * 2);
        save(scratch.projected, rows * C * 2);
      }
    }
    std::cout << "GDP layer=" << i << " prompt=27 decode=7 isolated+chained\n";
  }
  if (layers != 32 || in.peek() != EOF) throw std::runtime_error("unexpected GDP coverage");
  out.close();
  rt.free(pp);
  rt.free(counts);
  for (auto p : allocations) rt.free(p);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
