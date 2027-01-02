// Two-slot streaming on a small Pixtral tower against the CPU pass, including partial XMX tiles.
#include <cmath>
#include <random>

#include "cpu/features.h"
#include "models/nemochonk/vision.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;
using namespace engine::nemochonk;

int main() {
  if (const auto missing = missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("the CPU lacks " + missing + ", which the tests' ggml build uses");
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  Pool workers(3);
  Pixtral t;
  constexpr uint32_t d = 256, h = 768, e = 384;
  t.width = d;
  t.hidden = h;
  t.output = e;
  t.heads = 2;
  t.layers.resize(3);

  for (bool staged : {false, true}) {
    std::mt19937 rng(123);
    std::normal_distribution<float> normal;
    std::vector<uint64_t> sizes{2 * (t.pixels + 1) * d};
    for (size_t l = 0; l < t.layers.size(); ++l) sizes.push_back(2 * d * (2 + 4 * d + 3 * h));
    sizes.push_back(2 * (d + 4 * d * d + e * d + e * e));
    std::vector<uint8_t> slab(8 << 20);
    HostPool pool({4096, [&](void *, size_t n, int, int) {
                     EXPECT(n <= slab.size(), "staging overflow");
                     return slab.data();
                   }, [](void *, size_t) { return 0; }});
    shared::VisionWeights weights;
    weights.allocate(rt, pool, staged ? slab.size() : 0, sizes);
    auto *at = reinterpret_cast<ggml_bf16_t *>(weights.at(0));
    const auto fill = [&](uint32_t output, uint32_t k = 1) {
      auto *w = at;
      for (size_t i = 0; i < size_t(output) * k; ++i)
        *at++ = ggml_fp32_to_bf16(k == 1 ? 1.f : normal(rng) * (.45f / std::sqrt(float(k))));
      return w;
    };
    t.conv = fill(d, t.pixels);
    t.pre = fill(d);
    for (auto &l : t.layers)
      l = {fill(d), fill(d, d), fill(d, d), fill(d, d), fill(d, d), fill(d), fill(h, d), fill(h, d), fill(d, h)};
    t.post = fill(d);
    t.merger = fill(d, 4 * d);
    t.in = fill(e, d);
    t.out = fill(e, e);
    EXPECT(reinterpret_cast<uint8_t *>(at) == weights.at(0) + weights.size(), "unexpected stage layout");
    std::vector<uint8_t> pixels(6 * 10 * t.pixels);
    for (auto &p : pixels) p = uint8_t(rng());
    const auto before = rt.device_bytes(0), host = rt.host_bytes();
    for (uint32_t side : {2u, 10u}) {
      const Image im{0, 1, side == 2 ? 2u : 6u, side, pixels.data()};
      PixtralDevice device{rt, lib, before};
      EXPECT(device.encode(t, weights, im, workers).empty(), "used space reserved for text");
      device.available = rt.cards()[0].memory;
      auto bad = t;
      bad.heads = 0;
      try {
        device.encode(bad, weights, im, workers);
        EXPECT(false, "invalid head count accepted");
      } catch (const std::invalid_argument &) {
      }
      const auto ref = t.encode(im.pixels, im.grid_h, im.grid_w, workers);
      const auto got = device.encode(t, weights, im, workers);
      EXPECT(ref.size() == got.size(), "output shape");
      EXPECT(rt.device_bytes(0) == before && rt.host_bytes() == host, "retained image scratch");
      double diff = 0, norm = 0;
      for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ggml_bf16_to_fp32({ref[i]}), b = ggml_bf16_to_fp32({got[i]});
        diff += (a - b) * (a - b);
        norm += a * a;
      }
      EXPECT(std::sqrt(diff / norm) < .02, "relative error %.5g", std::sqrt(diff / norm));
    }
  }
}
