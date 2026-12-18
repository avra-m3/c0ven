// Replay the shortcut from pre-mixer residuals and the gate alone from saved normalized rows.
// The return projection takes the reference expert sum so routing cannot mask projection errors.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/router.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  if (argc != 5) throw std::invalid_argument("expected model, fixture, output and case");
  const std::string which = argv[4];
  if (which != "short" && which != "long") throw std::invalid_argument("unknown router fixture");
  const uint32_t prompt = which == "short" ? 27 : 2338, steps = which == "short" ? 8 : 3;
  const uint32_t capacity = (prompt + 7) / 8 * 8;
  SafetensorsSource source(argv[1]);
  const auto weights = load_weights(source);
  const auto &cfg = source.params;
  const auto pattern = cfg.at("hybrid_layer_pattern").get<std::string>();
  const auto &wide = cfg.at("residual").at("wide_residual");
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  const std::filesystem::path dir(argv[2]);
  std::ifstream in(dir / "input.bin", std::ios::binary), ref(dir / "ref.bin", std::ios::binary);
  std::ofstream out(std::filesystem::path(argv[3]) / "output.bin", std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  ref.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  Router router{{lib, trunk, 0, cfg.at("dim"), wide.at("num_residuals"), cfg.at("norm_eps"),
                 wide.at("retention").at("max_forget")}, cfg.at("moe").at("routed_scale")};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr auto E = Router::E, D = Router::latent, N = Router::experts, K = Router::used;
  const uint32_t poison = 0x7fc07fc0;
  std::vector<std::pair<void *, size_t>> buffers;
  auto alloc = [&](size_t bytes) {
    auto *p = rt.alloc_device(0, bytes);
    buffers.emplace_back(p, bytes);
    return p;
  };
  auto bf = [&](uint32_t width) { return static_cast<uint16_t *>(alloc(capacity * width * 2)); };
  auto *pre = bf(3 * E), *sum = bf(D), *read = bf(E), *norm = bf(E), *down = bf(D), *latent = bf(D), *up = bf(E);
  auto *isolated = bf(E);
  auto *counts = static_cast<uint32_t *>(rt.alloc_host(capacity / 8 * 4));
  auto *tile = static_cast<float *>(alloc(8 * E * 4));
  Router::Selection s{static_cast<float *>(alloc(capacity * N * 4)), static_cast<int32_t *>(alloc(capacity * K * 4)),
                      static_cast<float *>(alloc(capacity * K * 4))};
  std::vector<char> stage(capacity * 3 * E * 2);
  for (const auto &p : plan) {
    for (uint32_t step = 0; step < steps; ++step) {
      const uint32_t rows = step ? 1 : prompt;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      for (auto [ptr, bytes] : buffers) list.fill(ptr, &poison, 4, bytes);
      auto input = [&](std::ifstream &src, uint16_t *ptr, uint32_t width) {
        src.read(stage.data(), rows * width * 2);
        list.copy(ptr, stage.data(), rows * width * 2);
        list.synchronize();
      };
      auto save = [&](const void *ptr, uint32_t stride) {
        list.copy(stage.data(), ptr, rows * stride);
        list.synchronize();
        out.write(stage.data(), rows * stride);
      };
      auto selection = [&] {
        save(s.logits, N * 4);
        save(s.ids, K * 4);
        save(s.weights, K * 4);
      };
      input(in, pre, 3 * E);
      input(in, sum, D);
      Router::Batch batch{rows, counts, tile};
      router.begin(list, p.layer, batch, pre, read, norm, down, s);
      router.finish(list, p.layer, batch, sum, latent, up);
      save(read, E * 2);
      save(norm, E * 2);
      save(down, D * 2);
      save(latent, D * 2);
      save(up, E * 2);
      selection();
      ref.seekg(rows * E * 2, std::ios::cur);
      input(ref, isolated, E);
      ref.seekg(rows * (2 * (2 * D + E) + 4 * (N + 2 * K)), std::ios::cur);
      list.fill(s.logits, &poison, 4, rows * N * 4);
      list.fill(s.ids, &poison, 4, rows * K * 4);
      list.fill(s.weights, &poison, 4, rows * K * 4);
      router.gate(list, p.layer, batch, isolated, s);
      selection();
    }
  }
  if (plan.size() != 28 || in.peek() != EOF || ref.tellg() != std::streamoff(std::filesystem::file_size(dir / "ref.bin")))
    throw std::runtime_error("unexpected router coverage");
  out.close();
  std::cout << "router layers=" << plan.size() << " prompt=" << prompt << " steps=" << steps << '\n';
  rt.free(counts);
  for (auto [ptr, bytes] : buffers) rt.free(ptr);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
