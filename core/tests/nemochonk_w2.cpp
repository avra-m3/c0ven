// hidden.bin: activated FP32 rows in schedule order, 27 then 2338 for each FFN.
// Device times include the BF16 output cast. Input conversion and readback are untimed.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/ffn.h"

using namespace engine;
using namespace engine::nemochonk;

namespace {
constexpr std::array<uint32_t, 2> lengths{27, 2338};
constexpr uint32_t capacity = (lengths.back() + 7) / 8 * 8, E = FFN::E;

double median_ms(ze::Runtime &rt, uint64_t *ts, const FFN &ffn, const uint8_t *w2, uint32_t width,
                 uint32_t rows, const uint32_t *counts, FFN::Scratch s, uint16_t *out) {
  const auto &card = rt.cards()[0];
  ze::List list(rt, 0, ze::List::regular);
  list.timestamp(ts);
  list.barrier();
  for (uint32_t r = 0; r < rows; r += 8) {
    FFN::Scratch tile{s.hidden + r * width, s.down, s.hidden_bf16 + r * width};
    ffn.record_w2(list, w2, width, std::min(8u, rows - r), counts + r / 8, tile, out + r * E);
  }
  list.barrier();
  list.timestamp(ts + 1);
  list.close();
  auto run = [&] {
    list.execute();
    list.synchronize();
    const auto ticks = (ts[1] - ts[0]) & card.timestamp_mask;
    if (!ticks || !card.timer_hz) throw std::runtime_error("invalid device timestamps");
    return 1e3 * ticks / card.timer_hz;
  };
  double warmup = 0;
  while (warmup < 200) warmup += run();
  std::array<double, 9> times;
  for (auto &ms : times) ms = run();
  std::sort(times.begin(), times.end());
  return times[4];
}

void check(std::ostream &out, uint32_t index, uint32_t rows, const uint16_t *fp, const uint16_t *bf) {
  double a = 0, b = 0, diff = 0;
  for (uint32_t j = 0; j < rows * E; ++j) {
    const double x = std::bit_cast<float>(uint32_t(fp[j]) << 16);
    const double y = std::bit_cast<float>(uint32_t(bf[j]) << 16);
    a += x * x;
    b += y * y;
    diff += (x - y) * (x - y);
  }
  const double rel = std::sqrt(diff / a);
  out << index << '\t' << rows << '\t' << std::sqrt(a) << '\t' << std::sqrt(b) << '\t' << rel << '\n';
  if (!(a > 0 && b > 0 && std::isfinite(a) && std::isfinite(b) && rel <= 0.05))
    throw std::runtime_error("W2 sanity failed at layer " + std::to_string(index) + " rows " + std::to_string(rows));
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc != 4) throw std::invalid_argument("usage: nemochonk_w2 MODEL DIR OUT");
  SafetensorsSource source(argv[1]);
  const auto weights = load_weights(source);
  const auto pattern = source.params.at("hybrid_layer_pattern").get<std::string>();
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  std::ifstream in(std::filesystem::path(argv[2]) / "hidden.bin", std::ios::binary);
  std::filesystem::create_directories(argv[3]);
  std::ofstream out(std::filesystem::path(argv[3]) / "sanity.tsv");
  in.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "layer\trows\tfp32_l2\tbf16_l2\trel_l2\n" << std::setprecision(10);
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  ze::List copy(rt, 0, ze::List::immediate);
  constexpr uint32_t elements = capacity * FFN::dense;
  FFN::Scratch s{static_cast<float *>(rt.alloc_device(0, elements * 4)),
                 static_cast<float *>(rt.alloc_device(0, 8 * E * 4)),
                 static_cast<uint16_t *>(rt.alloc_device(0, elements * 2))};
  auto *output = static_cast<uint16_t *>(rt.alloc_device(0, capacity * E * 2));
  auto *counts = static_cast<uint32_t *>(rt.alloc_host((capacity / 8 + 1) * 4));
  auto *total = counts + capacity / 8;
  auto *ts = static_cast<uint64_t *>(rt.alloc_host(2 * sizeof(uint64_t)));
  std::vector<float> hidden(elements);
  std::vector<uint16_t> results(2 * capacity * E);
  double sums[2][2]{};
  uint32_t dense = 0, shared = 0;
  std::cout << "device samples=9 warmup_ms>=200 medians_ms\n" << std::fixed << std::setprecision(6);
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '-' && pattern[i] != 'E') continue;
    const bool expert = pattern[i] == 'E';
    const auto ordinal = expert ? shared++ : dense++;
    const auto width = expert ? FFN::shared : FFN::dense;
    const auto prefix = "layers." + std::to_string(i - expert) + (expert ? ".shared_experts." : ".ffn.ffn.");
    auto *w2 = trunk.trunk.at(prefix + "w2.weight");
    for (size_t k = 0; k < lengths.size(); ++k) {
      const auto rows = lengths[k], bytes = rows * width * 4;
      in.read(reinterpret_cast<char *>(hidden.data()), bytes);
      *total = rows;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      copy.copy(s.hidden, hidden.data(), bytes);
      copy.launch(lib.get(0, "common", "to_bf16_rows"), {s.hidden, width, width, total, s.hidden_bf16},
                  width / 64, rows, 1, 64);
      double ms[2];
      for (unsigned pass = 0; pass < 2; ++pass) {
        const bool bf = (ordinal + pass) % 2;
        FFN ffn{lib, trunk, 0, bf};
        const uint32_t poison = 0x7fc07fc0;
        copy.fill(output, &poison, 4, rows * E * 2);
        copy.synchronize();
        ms[bf] = median_ms(rt, ts, ffn, w2, width, rows, counts, s, output);
        sums[k][bf] += ms[bf];
        copy.copy(results.data() + bf * capacity * E, output, rows * E * 2);
        copy.synchronize();
      }
      check(out, i, rows, results.data(), results.data() + capacity * E);
      std::cout << "layer=" << i << (expert ? " shared" : " dense") << " rows=" << rows
                << " fp32_ms=" << ms[0] << " bf16_ms=" << ms[1] << '\n';
    }
  }
  if (dense != 4 || shared != 28 || in.peek() != EOF) throw std::runtime_error("unexpected W2 coverage");
  out.close();
  for (size_t k = 0; k < lengths.size(); ++k)
    std::cout << "sum rows=" << lengths[k] << " fp32_ms=" << sums[k][0] << " bf16_ms=" << sums[k][1] << '\n';
  rt.free(ts);
  rt.free(counts);
  rt.free(output);
  rt.free(s.hidden_bf16);
  rt.free(s.down);
  rt.free(s.hidden);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
