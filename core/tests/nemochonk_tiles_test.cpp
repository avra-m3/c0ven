// Scalar checks of SIMD8 tile layouts against untiled products. No device required.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "nemochonk_reference.h"
#include "test_util.h"

namespace {

// A lane holds two consecutive reduction terms for all eight rows of A, and one column of B.
using Tile = std::array<std::array<double, 8>, 8>;
template <class A, class B>
void mad(Tile &out, A a, B b) {
  for (unsigned l = 0; l < 8; ++l)
    for (unsigned j = 0; j < 2; ++j)
      for (unsigned m = 0; m < 8; ++m)
        for (unsigned n = 0; n < 8; ++n) out[m][n] += a(m, l, j) * b(n, 2 * l + j);
}

void attention(bool rounded) {
  constexpr unsigned cells = 35, width = 256;
  auto q = [](unsigned h, unsigned d) { return int((17 * h + 11 * d) % 13) - 6; };
  auto k = [](unsigned i, unsigned d) { return (int((i * 7 + d) % 19) - 9) / 16.; };
  auto v = [](unsigned i, unsigned d) { return int((i + d * 5) % 11) - 5; };
  auto round = [=](double x) { return rounded ? nano_ref::bf(x) : x; };
  double scores[8][cells], want[8][width]{};
  for (unsigned h = 0; h < 8; ++h) {
    double sum = 0;
    for (unsigned i = 0; i < cells; ++i) {
      double dot = 0;
      for (unsigned d = 0; d < width; ++d) dot += q(h, d) * k(i, d);
      sum += scores[h][i] = std::exp(round(dot) / 16);
    }
    for (unsigned i = 0; i < cells; ++i)
      for (unsigned d = 0; d < width; ++d) want[h][d] += round(scores[h][i] / sum) * v(i, d);
  }

  double got[8][width]{}, mx[8], denom[8]{};
  std::fill_n(mx, 8, -INFINITY);
  for (unsigned pass = 0; pass < 2; ++pass)
    for (unsigned i = 0; i < cells; i += 16) {
      Tile s[2]{};
      for (unsigned u = 0; u < 2; ++u)
        for (unsigned d = 0; d < width; d += 16)
          mad(s[u], [&](auto h, auto l, auto j) { return q(h, d + 2 * l + j); },
              [&](auto n, auto j) { return k(i + 8 * u + n, d + j); });
      for (unsigned h = 0; h < 8; ++h) {
        double peak = mx[h];
        for (unsigned j = 0; j < 16; ++j) {
          auto &x = s[j / 8][h][j % 8];
          x = i + j < cells ? round(x) / 16 : -INFINITY;
          peak = std::max(peak, x);
        }
        denom[h] *= std::exp(mx[h] - peak);
        mx[h] = peak;
        for (auto &tile : s)
          for (double &x : tile[h]) {
            x = std::exp(x - peak);
            if (pass) x = round(x / denom[h]);
            else denom[h] += x;
          }
      }
      if (!pass) continue;
      for (unsigned side = 0; side < 2; ++side)
        for (unsigned j = 0; j < width / 16; ++j) {
          Tile o{};
          const unsigned d = side * width / 2 + 8 * j;
          mad(o, [&](auto h, auto l, auto p) { return s[l / 4][h][(2 * l & 7) + p]; },
              [&](auto n, auto t) { return v(i + t, d + n); });
          for (unsigned h = 0; h < 8; ++h)
            for (unsigned n = 0; n < 8; ++n) got[h][d + n] += o[h][n];
        }
    }
  for (unsigned h = 0; h < 8; ++h)
    for (unsigned d = 0; d < width; ++d)
      EXPECT(std::abs(got[h][d] - want[h][d]) < 1e-12, "attention head %u dimension %u", h, d);
}

}  // namespace

int main() {
  attention(true);
  attention(false);
}
