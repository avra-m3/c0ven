// Replay each saved block input independently. Only the trunk is needed for these kernels.
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/hc.h"
#include "nemochonk_hash.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  if (argc != 4) throw std::invalid_argument("expected model, fixture and output directories");
  SafetensorsSource source(argv[1]);
  const auto w = load_weights(source);
  const auto &cfg = source.params;
  const auto pattern = cfg.at("hybrid_layer_pattern").get<std::string>();
  const auto &wide = cfg.at("residual").at("wide_residual");
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  const std::filesystem::path dir(argv[2]);
  std::ifstream in(dir / "input.bin", std::ios::binary);
  std::ofstream out(std::filesystem::path(argv[3]) / "output.bin", std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, w, plan);
  verify_projections(rt, w, trunk, dir / "projections.txt");
  Connections hc{lib, trunk, 0, cfg.at("dim"), wide.at("num_residuals"), cfg.at("norm_eps"),
                 wide.at("retention").at("max_forget")};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t prompt = 27;
  auto *ids = static_cast<uint32_t *>(rt.alloc_host(prompt * 4));
  const auto size = prompt * hc.width;
  auto *storage = static_cast<uint16_t *>(rt.alloc_device(0, 2 * size * (2 * hc.streams + 3)));
  auto *r = storage, *pre = r + hc.streams * size, *block = pre + hc.streams * size;
  auto *read = block + size, *norm = read + size;
  std::vector<uint16_t> staging(hc.streams * size);
  for (uint32_t step = 0; step < 8; ++step) {
    const uint32_t rows = step ? 1 : prompt, bytes = rows * hc.width * 2;
    auto upload = [&](uint16_t *p, uint32_t n) {
      in.read(reinterpret_cast<char *>(staging.data()), n);
      list.copy(p, staging.data(), n);
      list.synchronize();
    };
    auto save = [&](uint16_t *p, uint32_t n) {
      list.copy(staging.data(), p, n);
      list.synchronize();
      out.write(reinterpret_cast<char *>(staging.data()), n);
    };
    auto collapse = [&](uint16_t *p, const std::string &reader, const std::string &gamma) {
      hc.read(list, rows, p, reader, gamma, read, norm);
      save(read, bytes);
      save(norm, bytes);
    };
    in.read(reinterpret_cast<char *>(ids), rows * 4);
    for (uint32_t j = 0; j < rows; ++j)
      if (ids[j] >= 262144) throw std::runtime_error("bad token id");
    hc.embed(list, rows, ids, r);
    save(r, bytes * hc.streams);
    for (uint32_t i = 0; i < pattern.size(); ++i) {
      const char tag = pattern[i];
      const auto layer = "layers." + std::to_string(i - (tag == 'E')) + ".";
      const auto base = layer + (tag == 'M' || tag == '*' ? "attention" : "ffn");
      upload(r, bytes * hc.streams);
      upload(block, bytes);
      if (pattern[i + 1] == 'E') list.copy(pre, r, bytes * hc.streams);
      collapse(r, base + "_connection.reader", base + "_norm");
      hc.write(list, rows, r, base + "_connection.writer", block);
      save(r, bytes * hc.streams);
      if (tag == 'E') collapse(pre, layer + "shortcut_moe_reader", layer + "shortcut_moe_pre_norm");
    }
    upload(r, bytes * hc.streams);
    collapse(r, "wide_residual_readout", "norm");
    std::cout << "step=" << step << " rows=" << rows << " entries=" << pattern.size() << '\n';
  }
  if (in.peek() != EOF) throw std::runtime_error("trailing fixture data");
  out.close();
  rt.free(storage);
  rt.free(ids);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
