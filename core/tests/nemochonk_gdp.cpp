// Replay normalized inputs twice: isolated from HF state and chained on device.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "load/safetensors.h"
#include "models/nemochonk/mixers.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  const bool long_prompt = argc == 5 && std::string_view(argv[4]) == "long";
  if (argc != 4 && !long_prompt) throw std::invalid_argument("expected model, fixture and output directories [long]");
  const uint32_t prompt = long_prompt ? 2338 : 27, decode = long_prompt ? 2 : 7;
  const uint32_t capacity = long_prompt ? 2368 : 32;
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
  Mixers isolated(rt, lib, trunk, 4096, capacity), chained(rt, lib, trunk, 4096, capacity);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t E = GDP::E, C = GDP::C, V = GDP::V;
  std::vector<void *> allocations;
  auto alloc = [&](size_t bytes) {
    allocations.push_back(rt.alloc_device(0, bytes));
    return allocations.back();
  };
  auto bf16 = [&](size_t n) { return static_cast<uint16_t *>(alloc(n * 2)); };
  Mixers::GdpCapture capture{bf16(capacity * C), bf16(capacity * V)};
  auto *input = bf16(capacity * E), *output = bf16(capacity * E);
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
  uint32_t layers = 0;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != 'M') continue;
    ++layers;
    for (uint32_t step = 0; step <= decode; ++step) {
      const auto rows = step ? 1u : prompt;
      const auto pos = step ? prompt + step - 1 : 0u;
      upload(input, rows * E * 2);
      for (auto *mixers : {&isolated, &chained}) {
        const auto cache = mixers->gdp_cache(i);
        if (step) {
          if (mixers == &isolated) {
            // HF stores four samples. Only the last three enter the next convolution.
            in.ignore(C * 2);
            upload(cache.history, 3 * C * 2);
            upload(cache.state, GDP::state_size * 4);
          }
          list.copy(oldest, cache.history, C * 2);
          list.synchronize();  // run updates history on a separate list.
        }
        mixers->run(i, pos, rows, !step, input, output, &capture);
        save(output, rows * E * 2);
        save(step ? oldest : capture.projected + (rows - 4) * C, C * 2);
        save(cache.history, 3 * C * 2);
        save(cache.state, GDP::state_size * 4);
        save(capture.gated, rows * V * 2);
        save(capture.projected, rows * C * 2);
      }
    }
    std::cout << "GDP layer=" << i << " prompt=" << prompt << " decode=" << decode << " isolated+chained\n";
  }
  if (layers != 32 || in.peek() != EOF) throw std::runtime_error("unexpected GDP coverage");
  out.close();
  for (auto p : allocations) rt.free(p);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
