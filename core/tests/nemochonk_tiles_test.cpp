// Scalar checks of SIMD8 tile layouts against untiled products. No device required.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "nemochonk_products.h"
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

void index_scores() {
  constexpr unsigned rows = 7, keys = 67;
  auto q = [](unsigned r, unsigned h, unsigned d) { return int((11 * r + 3 * h + d) % 17) - 8; };
  auto k = [](unsigned c, unsigned d) { return int((7 * c + 11 * d) % 29) - 14; };
  for (unsigned r = 0; r < rows; r += 2)
    for (unsigned c = 0; c < keys; c += 8) {
      Tile dots{};
      for (unsigned d = 0; d < 128; d += 16)
        mad(dots, [&](auto m, auto l, auto j) {
          return r + m / 4 < rows ? q(r + m / 4, m % 4, d + 2 * l + j) : 0;
        }, [&](auto n, auto j) { return c + n < keys ? k(c + n, d + j) : 0; });
      for (unsigned m = 0; m < 8; ++m)
        for (unsigned n = 0; n < 8; ++n) {
          int want = 0;
          if (r + m / 4 < rows && c + n < keys)
            for (unsigned d = 0; d < 128; ++d) want += q(r + m / 4, m % 4, d) * k(c + n, d);
          EXPECT(dots[m][n] == want, "index row %u head %u key %u", r + m / 4, m % 4, c + n);
        }
    }
}

void products() {
  using P = nano_ref::Products;
  const P p;
  std::vector<double> scatter(P::n * P::rows, NAN);
  constexpr int doubled[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (auto t : p.tiles) {
    const auto *w = p.packed + t.slot * P::bytes;
    const auto end = t.start + t.count;
    for (unsigned r = t.start; r < end; r += 8)
      for (unsigned c = 0; c < P::n; c += 8) {
        Tile acc{};
        for (unsigned u = 0; u < P::k / 32; ++u) {
          Tile block{};
          for (unsigned h = 0; h < 2; ++h)
            mad(block, [&](auto m, auto l, auto j) {
              if (r + m >= end) return 0.f;
              return ggml_fp16_to_fp32(p.x[(r + m) * P::k + u * 32 + h * 16 + l * 2 + j]);
            }, [&](auto n, auto j) {
              const auto byte = w[(c + n) * (P::k / 2) + u * 16 + h * 8 + j / 2];
              return doubled[(j & 1) ? byte >> 4 : byte & 15];
            });
          for (unsigned m = 0; m < 8; ++m)
            for (unsigned n = 0; n < 8; ++n) {
              const auto e = w[P::n * P::k / 2 + (c + n) * (P::k / 32) + u];
              acc[m][n] += std::ldexp(block[m][n], e - 128);
            }
        }
        for (unsigned m = 0; m < 8 && r + m < end; ++m)
          for (unsigned n = 0; n < 8; ++n) scatter[p.asg[r + m] * P::n + c + n] = acc[m][n];
      }
  }
  for (unsigned r = 0; r < P::rows; ++r)
    for (unsigned c = 0; c < P::n; ++c)
      EXPECT(scatter[(P::rows - 1 - r) * P::n + c] == p.y[r * P::n + c], "MXFP4 row %u col %u", r, c);
}

}  // namespace

void check_wy();

int main() {
  attention(true);
  attention(false);
  products();
  index_scores();
  check_wy();
}
