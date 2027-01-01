// Compare unpacked rows and multi-row products bit for bit with ggml.
// The quantisers and reference dots require the CPU features of the tests' ggml build (cmake/ggml.cmake).
#include <cstring>
#include <random>
#include <vector>

#include "cpu/features.h"
#include "cpu/multirow.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "test_util.h"

using namespace engine;

static void check_decoder(ggml_type type, int width, bool packed_decoder) {
  const auto *tr = ggml_get_type_traits(type);
  const auto decode = row_decoder_for(type);
  EXPECT(decode && (decode != tr->to_float) == packed_decoder, "%s: wrong decoder", ggml_type_name(type));
  const size_t bytes = ggml_row_size(type, width);
  std::vector<uint8_t> packed(bytes + 2);
  std::mt19937 rng(13);
  for (auto &b : packed) b = rng();
  if (packed_decoder) {
    std::vector<float> want(width + 2, -1), got(width + 2, -1);
    for (unsigned i = 0; i < 256; ++i) {
      tr->to_float(packed.data() + 2, want.data() + 1, width);
      decode(packed.data() + 2, got.data() + 1, width);
      EXPECT(!std::memcmp(want.data(), got.data(), want.size() * sizeof(float)),
             "%s, width %d: row %u differs from to_float", ggml_type_name(type), width, i);
      for (auto &b : packed) b = rng();
    }
  }
  Pool pool(2);
  const size_t rows = 65536 / width + 3;
  std::vector<const uint8_t *> inputs(rows);
  std::vector<float> expected(rows * width), actual(rows * width);
  for (size_t i = 0; i < rows; ++i) {
    inputs[i] = packed.data() + (i % 2) * 2;
    tr->to_float(inputs[i], expected.data() + i * width, width);
  }
  decode_rows(pool, type, inputs, width, actual.data());
  EXPECT(!std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)),
         "%s: parallel rows differ from to_float", ggml_type_name(type));
}

int main() {
  if (const std::string missing = missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("the CPU lacks " + missing + ", which the tests' ggml build uses");
  ggml_cpu_init();
  const std::string missing = missing_cpu_features("avx2,fma,f16c");
  const bool packed = missing.empty();
  check_decoder(GGML_TYPE_IQ4_NL, 160, packed);
  check_decoder(GGML_TYPE_IQ4_XS, 2560, packed);
  check_decoder(GGML_TYPE_Q8_0, 128, packed);
  check_decoder(GGML_TYPE_Q4_0, 32, false);
  EXPECT(dot_rows_for(GGML_TYPE_Q8_0) == nullptr, "a type without a multi-row path returned a function");
  if (!packed) {
    EXPECT(dot_rows_for(GGML_TYPE_IQ2_S) == nullptr, "multi-row function without its CPU features");
    return test::skip("the packed dot products require " + missing);
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  // Gate and up types are rows of 2,560 values; down's IQ4_NL and Q2_0 are 320 or 640, a card's half of K or all of it.
  const struct {
    ggml_type type;
    int K;
  } cases[] = {{GGML_TYPE_IQ2_S, 2560}, {GGML_TYPE_IQ3_XXS, 2560}, {GGML_TYPE_IQ3_S, 2560}, {GGML_TYPE_IQ4_XS, 2560},
               {GGML_TYPE_IQ4_NL, 320}, {GGML_TYPE_IQ4_NL, 640}, {GGML_TYPE_Q2_0, 320}, {GGML_TYPE_Q2_0, 640}};
  for (const auto &c : cases) {
    const auto *tr = ggml_get_type_traits_cpu(c.type);
    const auto *qt = ggml_get_type_traits_cpu(tr->vec_dot_type);
    const int rows = 64, RMAX = 16;
    const size_t rb = ggml_row_size(c.type, c.K), yb = ggml_row_size(tr->vec_dot_type, c.K);
    std::vector<float> f((size_t)rows * c.K);
    for (auto &v : f) v = normal(rng) * 0.02f;
    // Cover every sign byte, including runs of eight identical signs.
    for (int i = 0; i < 2048; ++i) f[i] = (((i / 8) >> (i % 8)) & 1) ? -0.02f : 0.02f;
    std::vector<uint8_t> W((size_t)rows * rb), Y((size_t)RMAX * yb);
    ggml_quantize_init(c.type);
    ggml_quantize_chunk(c.type, f.data(), W.data(), 0, rows, c.K, nullptr);
    std::vector<float> x(c.K);
    for (int r = 0; r < RMAX; r++) {
      for (auto &v : x) v = normal(rng);
      if (r == 0)
        for (int k = 0; k < c.K; ++k) x[k] = (k / 32) % 2 ? -1.0f : 1.0f;
      qt->from_float(x.data(), Y.data() + r * yb, c.K);
    }
    const void *ys[RMAX];
    for (int r = 0; r < RMAX; r++) ys[r] = Y.data() + r * yb;
    const DotRows dr = dot_rows_for(c.type);
    EXPECT(dr != nullptr, "%s: no function", ggml_type_name(c.type));
    uint32_t wrong = 0;
    for (int R = 1; R <= RMAX; R++)
      for (int i = 0; i < rows; i++) {
        float want[RMAX], got[RMAX];
        for (int r = 0; r < R; r++) tr->vec_dot(c.K, &want[r], 0, W.data() + i * rb, 0, ys[r], 0, 1);
        dr(c.K, W.data() + i * rb, ys, R, got);
        for (int r = 0; r < R; r++) wrong += std::memcmp(&want[r], &got[r], 4) != 0;
      }
    EXPECT(wrong == 0, "%s, K %d: %u sums differ from vec_dot", ggml_type_name(c.type), c.K, wrong);
    std::printf("%s, K %d: 1 to %d rows, same bits as vec_dot\n", ggml_type_name(c.type), c.K, RMAX);
  }
  std::printf("multirow_test: ok\n");
  return 0;
}
