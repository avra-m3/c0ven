// Replay each saved FFN input in schedule order, then step order.
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "load/safetensors.h"
#include "models/nemochonk/ffn.h"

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
  const char *mode = std::getenv("NANO_FFN_BF16");
  FFN ffn{lib, trunk, 0, mode && std::string_view(mode) == "1"};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t capacity = 32, E = FFN::E, tile = 8 * FFN::dense;
  auto *input = static_cast<uint16_t *>(rt.alloc_device(0, capacity * E * 2));
  auto *output = static_cast<uint16_t *>(rt.alloc_device(0, capacity * E * 2));
  FFN::Scratch s{static_cast<float *>(rt.alloc_device(0, tile * 4)),
                 static_cast<float *>(rt.alloc_device(0, 8 * E * 4))};
  if (ffn.bf16_hidden) s.hidden_bf16 = static_cast<uint16_t *>(rt.alloc_device(0, tile * 2));
  auto *counts = static_cast<uint32_t *>(rt.alloc_host(capacity / 8 * 4));
  std::vector<char> stage(capacity * E * 2);
  uint32_t poison = 0x7fc07fc0, dense = 0, shared = 0;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '-' && pattern[i] != 'E') continue;
    const bool expert = pattern[i] == 'E';
    if (expert) ++shared;
    else ++dense;
    for (uint32_t step = 0; step < 8; ++step) {
      const uint32_t rows = step ? 1 : 27, bytes = rows * E * 2;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      in.read(stage.data(), bytes);
      list.fill(input, &poison, 4, stage.size());
      list.fill(output, &poison, 4, stage.size());
      list.fill(s.hidden, &poison, 4, tile * 4);
      if (s.hidden_bf16) list.fill(s.hidden_bf16, &poison, 4, tile * 2);
      list.fill(s.down, &poison, 4, 8 * E * 4);
      list.copy(input, stage.data(), bytes);
      ffn.record(list, i, expert, rows, counts, input, s, output);
      list.copy(stage.data(), output, bytes);
      list.synchronize();
      out.write(stage.data(), bytes);
    }
  }
  if (dense != 4 || shared != 28 || in.peek() != EOF) throw std::runtime_error("unexpected FFN coverage");
  out.close();
  std::cout << "dense=" << dense << " shared=" << shared << " steps=8 hidden="
            << (ffn.bf16_hidden ? "bf16" : "fp32") << '\n';
  rt.free(counts);
  if (s.hidden_bf16) rt.free(s.hidden_bf16);
  rt.free(s.hidden);
  rt.free(s.down);
  rt.free(output);
  rt.free(input);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
