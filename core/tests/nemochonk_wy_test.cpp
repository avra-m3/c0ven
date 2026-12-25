// Compare the chunked triangular solve and the two contributions to each read with token-by-token GDP.
#include "nemochonk_chunk.h"
#include "test_util.h"

void check_wy() {
  using C = nano_ref::Chunk;
  const C ref;
  std::vector<double> state(C::k * C::v), raw(C::rows * C::v);
  auto half = [](double x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); };
  auto decay = [](unsigned first, unsigned end) {
    double gamma = 1;
    for (unsigned i = first; i < end; ++i) gamma *= C::decay(i);
    return gamma;
  };
  for (unsigned a = 0; a < C::steps; a += 64) {
    const auto end = std::min(C::steps, a + 64);
    double w[64][C::k]{}, u[64][C::v]{};
    for (unsigned i = a; i < end; ++i) {
      auto &wi = w[i - a];
      auto &ui = u[i - a];
      wi[C::key(i)] = .5 * decay(a, i + 1);
      for (unsigned c = 0; c < C::v; ++c) ui[c] = .5 * C::value(i, c);
      for (unsigned j = a; j < i; ++j) {
        if (C::key(i) != C::key(j)) continue;
        const double l = .5 * decay(j + 1, i + 1);
        for (unsigned d = 0; d < C::k; ++d) wi[d] -= l * w[j - a][d];
        for (unsigned c = 0; c < C::v; ++c) ui[c] -= l * u[j - a][c];
      }
    }
    for (unsigned c = 0; c < C::v; ++c) {
      auto *s = state.data() + c * C::k;
      for (unsigned i = a; i < end; ++i) {
        double dot = 0;
        for (unsigned d = 0; d < C::k; ++d) dot += half(w[i - a][d]) * half(s[d]);
        u[i - a][c] = half(half(u[i - a][c]) - dot);
        if (i % 3 != 2) continue;
        double read = half(decay(a, i + 1) * half(s[C::query(i)]));
        for (unsigned j = a; j <= i; ++j)
          if (C::key(j) == C::query(i)) read += half(decay(j + 1, i + 1)) * u[j - a][c];
        raw[i / 3 * C::v + c] = read / std::sqrt(double(C::k));
      }
      for (unsigned d = 0; d < C::k; ++d) s[d] *= decay(a, end);
      for (unsigned i = a; i < end; ++i) s[C::key(i)] += half(decay(i + 1, end) * u[i - a][c]);
    }
  }
  EXPECT(state == ref.state, "chunked GDP final state");
  EXPECT(raw == ref.raw, "chunked GDP prompt reads");
}
