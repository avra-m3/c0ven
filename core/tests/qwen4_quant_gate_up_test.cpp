// Qwen4's grouped a8 rows and integer gate/up against CPU quantization and ggml's dequantized weights.
#include <algorithm>
#include <cctype>
#include <numeric>

#include "load/runs.h"
#include "models/qwen4/kernel_sizes.h"
#include "moe_tile.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

// The gate is 32 and SiLU(32) rounds to 32 in fp32. Up selects one activation with an integer coefficient.
int exact_row(uint32_t type, uint32_t r, uint8_t *g, uint8_t *v, size_t row_bytes) {
  std::fill_n(g, row_bytes, 0);
  std::fill_n(v, row_bytes, 0);
  auto scale = [](uint8_t *p, float x) {
    const uint16_t h = ggml_fp32_to_fp16(x);
    std::memcpy(p, &h, 2);
  };
  const uint32_t u = 1 + r % 2, q = (r * 7 + 9) % 16;
  scale(g, 32);
  if (type == QT_Q4_K) {
    g[4] = 1;
    g[16] = 1;
    scale(v, 1);
    scale(v + 2, 1);
    v[4 + u] = 1;
    v[8 + u] = 3;
    const uint32_t shift = (u & 1) * 4;
    uint8_t *qs = v + 16 + 32 * (u / 2);
    std::fill_n(qs, 32, (uint8_t)(3 << shift));
    qs[r] = (uint8_t)(q << shift);
    return (int)q - 3;
  }
  std::fill_n(g + 2, 16, 0x88);
  g[2] = 0x89;
  uint8_t *b = v + u * quant_block_bytes(type);
  scale(b, 1);
  std::fill_n(b + 2, 16, 0x88);
  b[2 + r % 16] = (uint8_t)(r < 16 ? 0x80 | q : (q << 4) | 8);
  return (int)q - 8;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  constexpr uint32_t card = 0, K = Q_EMBD, T = 9, A = T * Q_USED, compact = K + K / 8;
  if (rt.cards()[card].ip() != "20.1.0") return test::skip("requires bmg-g21");
  ze::Library lib(rt);
  ze::List L(rt, card, ze::List::immediate);
  auto *x = static_cast<uint16_t *>(rt.alloc_host(T * K * 2));
  auto *inv = static_cast<uint32_t *>(rt.alloc_host(A * 4));
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  L.copy(grids, codebooks().data(), QGRID_BYTES);
  uint8_t *grouped[2];
  constexpr uint8_t guard = 0xcd;
  *pp = {};
  pp->n = T;
  std::mt19937 rng(114);
  std::iota(inv, inv + A, 0u);
  std::shuffle(inv, inv + A, rng);
  std::vector<uint32_t> token(A);
  for (uint32_t a = 0; a < A; a++) token[inv[a]] = a / Q_USED;
  std::vector<float> xf(T * K), scales(T * K / 32);
  std::vector<int8_t> codes(T * K);
  for (uint32_t u = 0; u < T * K / 32; u++) {
    float amax = 0;
    for (uint32_t j = 0; j < 32; j++) {
      const uint32_t i = u * 32 + j;
      x[i] = ggml_fp32_to_fp16(u % 13 ? ((int)(rng() % 89) - (u % 3 ? 24 : 63)) * 0.03125f : 0.0f);
      if (u % (K / 32) < 3) {
        const int q = j == 31 ? 127 : j == 0 ? 1 : (int)((j * 7 + u * 13) % 35) - 17;
        x[i] = ggml_fp32_to_fp16((float)q);
      }
      amax = std::max(amax, std::abs(ggml_fp16_to_fp32(x[i])));
    }
    const float d = scales[u] = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
    for (uint32_t j = 0; j < 32; j++) {
      const uint32_t i = u * 32 + j;
      codes[i] = (int8_t)std::round(ggml_fp16_to_fp32(x[i]) * id);
      xf[i] = d * codes[i];
    }
  }
  for (bool affine : {false, true}) {
    const uint32_t stride = compact + (affine ? K / 8 : 0);
    auto *xg = grouped[affine] = static_cast<uint8_t *>(rt.alloc_host((A + 1) * stride));
    std::fill_n(xg, (A + 1) * stride, guard);
    L.launch(lib.get(card, "qwen4_35b_prompt", "p_moe_scatter_a8"), {x, inv, pp, xg, stride},
             (K / 32 + 3) / 4, T + 1, 1, 64);
    L.synchronize();
    for (uint32_t a = 0; a < A; a++) {
      const uint32_t t = token[a];
      const uint8_t *row = xg + a * stride;
      EXPECT(std::memcmp(row, &codes[t * K], K) == 0, "activation codes, row %u", a);
      for (uint32_t u = 0; u < K / 32; u++) {
        EXPECT(reinterpret_cast<const float *>(row + K)[u] == scales[t * K / 32 + u], "scale %u,%u", a, u);
        if (affine) {
          const auto *q = &codes[t * K + u * 32];
          EXPECT(reinterpret_cast<const int32_t *>(row + compact)[u] == std::accumulate(q, q + 32, 0), "sum %u,%u", a, u);
        }
      }
    }
    EXPECT(std::all_of(xg + A * stride, xg + (A + 1) * stride, [](uint8_t b) { return b == guard; }), "scatter tail");
  }
  auto *tiles = static_cast<MoeTile *>(rt.alloc_host(2 * sizeof(MoeTile)));
  auto *nt = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *out = static_cast<uint16_t *>(rt.alloc_host((A + 1) * 256 * 2));
  *nt = 2;
  tiles[0] = {0, 1, 1, MOE_TILE};
  tiles[1] = {0, 1, 1 + MOE_TILE, A - 1 - MOE_TILE};
  for (uint32_t N : {100u, 256u}) {
    for (uint32_t type : test::quant_types()) {
      if (!QUANT_GATE_I8(type) && !QUANT_GATE_PACKED_Q4(type)) continue;
      if (N == 256 && type != QT_Q4_K && type != QT_Q5_K) continue;
      const bool affine = type == QT_Q4_K || type == QT_Q5_K || type == QT_Q5_1;
      const uint32_t stride = compact + (affine ? K / 8 : 0);
      auto *xg = grouped[affine];
      const uint32_t exact = type == QT_Q4_K || type == QT_Q4_0 ? 32 : 0;
      const uint32_t bpr = K / quant_block_values(type), count = N * bpr;
      auto gate = test::random_blocks(type, count, rng), up = test::random_blocks(type, count, rng);
      int coeff[32];
      const size_t row_bytes = gate.size() / N;
      for (uint32_t r = 0; r < exact; r++)
        coeff[r] = exact_row(type, r, gate.data() + r * row_bytes, up.data() + r * row_bytes, row_bytes);
      // In Q5_1 the stored min is added; in Q5_K it is subtracted. Isolate both signs from the dot.
      const bool q5_min = type == QT_Q5_1 || type == QT_Q5_K;
      if (q5_min) {
        for (uint32_t r = 0; r < 2; r++) {
          for (auto *src : {&gate, &up}) {
            auto *p = src->data() + r * row_bytes;
            std::fill_n(p, row_bytes, 0);
            float m = src == &up && r == 1 ? -0.25f : 0.25f;
            const uint16_t h = ggml_fp32_to_fp16(type == QT_Q5_K ? -m : m);
            std::memcpy(p + 2, &h, 2);
            if (type == QT_Q5_K) p[8] = 1;
          }
        }
      }
      std::vector<float> gw(N * K), uw(N * K);
      const auto dequant = ggml_get_type_traits((ggml_type)type)->to_float;
      dequant(gate.data(), gw.data(), N * K);
      dequant(up.data(), uw.data(), N * K);
      std::vector<double> ref(T * N);
      double maxref = 0;
      for (uint32_t t = 0; t < T; t++)
        for (uint32_t r = exact; r < N; r++) {
          double g = 0, v = 0;
          for (uint32_t k = 0; k < K; k++) {
            g += (double)xf[t * K + k] * gw[r * K + k];
            v += (double)xf[t * K + k] * uw[r * K + k];
          }
          ref[t * N + r] = (g / (1 + std::exp(-g))) * v;
          if (!q5_min || r >= 2) maxref = std::max(maxref, std::abs(ref[t * N + r]));
        }
      EXPECT(maxref > 0 && maxref < 65504, "type %u: random reference out of fp16 range: %g", type, maxref);
      std::string name = ggml_type_name((ggml_type)type);
      std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char)std::tolower(c); });
      for (bool file : {false, true}) {
        const uint64_t bytes = file ? gate.size() : runs_bytes(type, count);
        const uint64_t up_off = (bytes + 255) & ~255ull, slot = up_off * 2;
        auto *w = static_cast<uint8_t *>(rt.alloc_host(2 * slot + QUANT_FILE_PAD));
        std::fill_n(w, 2 * slot + QUANT_FILE_PAD, 0);
        for (uint32_t j = 0; j < 2; j++) {
          uint8_t *dst = w + slot + j * up_off;
          const auto &src = j ? up : gate;
          if (file) std::memcpy(dst, src.data(), bytes);
          else to_runs(type, {{src.data(), src.size() / N, 0, N, 0, bpr}}, dst);
        }
        const std::string mod = "qgemm_" + name + (file ? "_file" : "");
        for (uint32_t sigma : {0u, 1u}) {
          std::fill_n(out, (A + 1) * N, 0x7e00u);
          L.launch(lib.get(card, mod, "moe_gate_up_a8_t"),
                   {w, slot, tiles, nt, N, bpr, up_off, xg, K, stride, out, sigma, grids},
                   (N + 63) / 64, *nt + 1, 1, 64);
          L.synchronize();
          for (uint32_t r = 0; r < N; r++) {
            EXPECT(out[r] == 0x7e00 && out[A * N + r] == 0x7e00, "%s: tile bounds", mod.c_str());
            const uint32_t c = sigma ? ((r & ~3u) | ((r & 1u) << 1) | ((r & 2u) >> 1)) : r;
            for (uint32_t a = 1; a < A; a++) {
              if (r < exact) {
                // |dot| <= 12*127. All multiples of 32 in this range of outputs are exact in fp16.
                const int dot = coeff[r] * codes[token[a] * K + (1 + r % 2) * 32 + r];
                EXPECT(ggml_fp16_to_fp32(out[a * N + c]) == 32 * dot,
                       "%s sigma %u [%u,%u]: integer dot differs from %d", mod.c_str(), sigma, a, r, dot);
                continue;
              }
              const double got = ggml_fp16_to_fp32(out[a * N + c]), want = ref[token[a] * N + r];
              const double bound = 2e-3 * (q5_min && r < 2 ? std::abs(want) : maxref);
              EXPECT(std::abs(got - want) <= bound, "%s sigma %u [%u,%u] %.5g != %.5g", mod.c_str(), sigma, a, r,
                     got, want);
            }
          }
        }
        rt.free(w);
      }
    }
  }
  return 0;
}
