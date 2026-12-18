// Replay every MoE from its two saved residuals. One placement spans prompt and decode.
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/moe.h"
#include "models/nemochonk/placement.h"
#include "nemochonk_profile.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  if (argc != 6) throw std::invalid_argument("expected model, fixture, output, short|long|probe, PCI address");
  const std::string which = argv[4];
  const bool probe = which == "probe";
  if (which != "short" && which != "long" && !probe) throw std::invalid_argument("invalid replay mode");
  // Order control: long prompt and its two decode inputs, then seven independent short decode inputs.
  const uint32_t prompt = which == "short" ? 27 : 2338, steps = which == "short" ? 8 : probe ? 10 : 3;
  const std::filesystem::path dir(argv[2]), out(argv[3]);
  SafetensorsSource source(argv[1]);
  const auto weights = load_weights(source);
  const auto &cfg = source.params;
  const auto &wide = cfg.at("residual").at("wide_residual");
  const auto pattern = cfg.at("hybrid_layer_pattern").get<std::string>();
  std::ifstream layout(out / "plan");
  layout.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != 'E') continue;
    LayerPlan p{};
    layout >> p.layer >> p.gpu >> p.host >> p.disk;
    if (p.layer != i - 1 || p.gpu + p.host + p.disk != 512) throw std::runtime_error("bad placement");
    plan.push_back(p);
  }
  if (plan.size() != 28) throw std::runtime_error("bad MoE count");
  apply_placement(plan, (dir / "profile.bin").c_str());
  std::ofstream placement(out / "placement.tsv");
  placement.exceptions(std::ios::badbit | std::ios::failbit);
  for (const auto &p : plan)
    for (uint32_t j = 0; j < p.order.size(); ++j)
      placement << p.layer + 1 << '\t' << p.order[j] << '\t'
                << (j < p.gpu            ? "gpu"
                    : j < p.gpu + p.host ? "host"
                                         : "disk")
                << '\n';
  placement.close();
  ze::Runtime rt;
  if (rt.ncards() != 1 || rt.cards()[0].pci != argv[5]) throw std::runtime_error("unexpected card");
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  std::cout << "LOADED" << std::endl;
  std::string ready;
  if (!(std::cin >> ready) || ready != "verify") throw std::runtime_error("missing placement confirmation");
  Router router{{lib, trunk, 0, cfg.at("dim"), wide.at("num_residuals"), cfg.at("norm_eps"),
                 wide.at("retention").at("max_forget")},
                cfg.at("moe").at("routed_scale")};
  Moe moe(rt, router, trunk, prompt, 16);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr auto E = Router::E, D = Router::latent, K = Router::used;
  auto alloc = [&](size_t width) { return static_cast<uint16_t *>(rt.alloc_device(0, prompt * width * 2)); };
  auto *pre = alloc(3 * E), *post = alloc(3 * E), *sum = alloc(D), *ffn = alloc(E);
  std::vector<int32_t> ids(prompt * K);
  std::vector<float> w(prompt * K);
  Routes forced{ids.data(), w.data()};
  std::vector<char> stage(prompt * 3 * E * 2);
  std::array<std::string, 2> modes{"forced", "own"};
  if (probe) std::swap(modes[0], modes[1]);
  for (const auto &mode : modes) {
    std::filesystem::create_directory(out / mode);
    std::ifstream in(dir / "input.bin", std::ios::binary);
    std::ofstream result(out / mode / "output.bin", std::ios::binary), times(out / mode / "times.tsv");
    for (std::ios *s : std::initializer_list<std::ios *>{&in, &result, &times})
      s->exceptions(std::ios::badbit | std::ios::failbit);
    times << "step\tlayer\trows\tgpu\thost\tdisk\tdisk_bytes\tgpu_ms\tcpu_ms\tread_ms\twait_ms\toverlap_ms\tjoin_"
             "ms\twall_ms\tread_overlap_ms\n"
          << std::setprecision(12);
    for (uint32_t step = 0; step < steps; ++step) {
      const uint32_t n = step ? 1 : prompt;
      for (const auto &p : plan) {
        for (auto *dst : {pre, post}) {
          in.read(stage.data(), n * 3 * E * 2);
          list.copy(dst, stage.data(), n * 3 * E * 2);
          list.synchronize();
        }
        in.read(reinterpret_cast<char *>(ids.data()), n * K * 4);
        in.read(reinterpret_cast<char *>(w.data()), n * K * 4);
        const auto t = moe.run(p.layer, n, pre, post, sum, ffn, mode == "forced" ? &forced : nullptr);
        if (t.gpu + t.host + t.disk != n * K) throw std::runtime_error("incomplete routing");
        times << step << '\t' << p.layer + 1 << '\t' << n << '\t' << t.gpu << '\t' << t.host << '\t' << t.disk << '\t'
              << t.disk_bytes << '\t' << t.gpu_ms << '\t' << t.cpu_ms << '\t' << t.read_ms << '\t' << t.wait_ms << '\t'
              << t.overlap_ms << '\t' << t.join_ms << '\t' << t.wall_ms << '\t' << t.read_overlap_ms << std::endl;
        auto save = [&](const void *src, uint32_t bytes) {
          list.copy(stage.data(), src, bytes);
          list.synchronize();
          result.write(stage.data(), bytes);
        };
        save(sum, n * D * 2);
        save(ffn, n * E * 2);
        save(moe.selected().ids, n * K * 4);
        save(moe.selected().weights, n * K * 4);
      }
      std::cout << mode << " step=" << step << " rows=" << n << " layers=" << plan.size() << std::endl;
    }
    if (in.peek() != EOF) throw std::runtime_error("trailing input");
    result.close();
    times.close();
  }
  for (auto *p : {pre, post, sum, ffn}) rt.free(p);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
