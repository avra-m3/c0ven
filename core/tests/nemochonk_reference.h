// Scalar Nano decode references. The connection and GDP use double between BF16 tensor boundaries.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "ggml.h"

namespace nano_ref {

inline double bf(double x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); }
inline double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

inline double squares(const double *x, uint32_t n) {
  return std::inner_product(x, x + n, x, 0.);
}

// Nano's static stream weights: WideResidualConnection and WideResidualReadout in
// Mistral's wide_residual.py (revision in docs/measurements/REFERENCE_OUTPUTS.md).
inline void connection(uint32_t width, uint32_t streams, ggml_bf16_t *residual, const ggml_bf16_t *writer,
                       const ggml_bf16_t *retention, double max_forget, const ggml_bf16_t *block,
                       const ggml_bf16_t *reader, const ggml_bf16_t *gamma, double eps, ggml_bf16_t *norm) {
  std::vector<double> mix(width);
  for (uint32_t s = 0; s < streams; ++s) {
    const double keep = bf(1 - max_forget * sigmoid(-ggml_bf16_to_fp32(retention[s])));
    const double write = bf(2 * sigmoid(ggml_bf16_to_fp32(writer[s])));
    const double read = bf(sigmoid(ggml_bf16_to_fp32(reader[s])));
    for (uint32_t i = 0; i < width; ++i) {
      auto &x = residual[s * width + i];
      x = ggml_fp32_to_bf16(bf(keep * ggml_bf16_to_fp32(x)) + write * ggml_bf16_to_fp32(block[i]));
      mix[i] += read * ggml_bf16_to_fp32(x);
    }
  }
  for (double &x : mix) x = bf(x);
  const double rms = std::sqrt(squares(mix.data(), width) / width + eps);
  for (uint32_t i = 0; i < width; ++i) norm[i] = ggml_fp32_to_bf16(mix[i] / rms * ggml_bf16_to_fp32(gamma[i]));
}

// MODEL_LAYER.md §2.3–2.5. Mistral's gdp.py groups three updates per head, with one
// decay before the updates and one read after them. SiLU gates the read before RMSNorm.
struct Gdp {
  static constexpr uint32_t heads = 2, key = 128, value = 64, updates = 3;
  static constexpr uint32_t q = heads * key, v = heads * value, c = q + updates * (q + v);
  std::vector<ggml_bf16_t> history;
  std::vector<double> u, state;
  ggml_bf16_t out[v];

  explicit Gdp(const ggml_bf16_t *initial) : history(initial, initial + 3 * c), u(c), state(v * key) {}

  void convolve(const ggml_bf16_t *x, const ggml_bf16_t *taps) {
    for (uint32_t i = 0; i < c; ++i) {
      double sum = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        const auto input = j == 3 ? x[i] : history[j * c + i];
        sum += double(ggml_bf16_to_fp32(input)) * ggml_bf16_to_fp32(taps[4 * i + j]);
      }
      const double a = bf(sum);
      u[i] = bf(a * sigmoid(a));
    }
    std::copy(history.begin() + c, history.end(), history.begin());
    std::copy_n(x, c, history.begin() + 2 * c);
    for (uint32_t i = 0; i < (1 + updates) * q; i += key) {
      const double length = std::sqrt(squares(&u[i], key) + 1e-6);
      for (uint32_t j = 0; j < key; ++j) u[i + j] /= length;
    }
  }

  void decode(const float *a, const float *b, const ggml_bf16_t *log_a, const ggml_bf16_t *dt,
              const float *z, const ggml_bf16_t *norm) {
    for (uint32_t h = 0; h < heads; ++h) {
      const double softplus = std::log1p(std::exp(bf(a[h]) + ggml_bf16_to_fp32(dt[h])));
      const double decay = std::exp(-std::exp(double(ggml_bf16_to_fp32(log_a[h]))) * softplus);
      const double *query = &u[h * key];
      double gated[value];
      for (uint32_t j = 0; j < value; ++j) {
        const uint32_t col = h * value + j;
        double *s = &state[col * key];
        for (uint32_t i = 0; i < key; ++i) s[i] *= decay;
        for (uint32_t t = h * updates; t < (h + 1) * updates; ++t) {
          const double *k = &u[q + t * key];
          const double target = u[(1 + updates) * q + t * value + j];
          const double error = target - std::inner_product(s, s + key, k, 0.);
          const double delta = sigmoid(bf(b[t])) * error;
          for (uint32_t i = 0; i < key; ++i) s[i] += delta * k[i];
        }
        const double read = std::inner_product(s, s + key, query, 0.) / std::sqrt(double(key));
        const double gate = bf(z[col]);
        gated[j] = bf(read) * gate * sigmoid(gate);
      }
      const double rms = std::sqrt(squares(gated, value) / value + 1e-5);
      for (uint32_t j = 0; j < value; ++j) {
        const uint32_t col = h * value + j;
        out[col] = ggml_fp32_to_bf16(gated[j] / rms * ggml_bf16_to_fp32(norm[col]));
      }
    }
  }
};

inline constexpr double e2m1[] = {0, .5, 1, 1.5, 2, 3, 4, 6};

// The least power of two that covers the block with magnitude 6. Midpoints round
// away from zero, and zero has no sign. An all-zero block uses scale byte zero.
inline std::vector<uint8_t> mxfp4(const ggml_bf16_t *w, uint32_t count) {
  std::vector<uint8_t> packed(count / 2 + count / 32);
  for (uint32_t start = 0; start < count; start += 32) {
    double peak = 0;
    for (uint32_t j = 0; j < 32; ++j) peak = std::max(peak, std::abs(double(ggml_bf16_to_fp32(w[start + j]))));
    if (peak == 0) continue;
    const int exponent = std::clamp(int(std::ceil(std::log2(peak / 6))), -126, 127);
    packed[count / 2 + start / 32] = exponent + 127;
    for (uint32_t i = start; i < start + 32; ++i) {
      const double x = ggml_bf16_to_fp32(w[i]);
      const double magnitude = std::ldexp(std::abs(x), -exponent);
      uint8_t code = 0;
      for (uint8_t j = 1; j < 8; ++j)
        if (std::abs(magnitude - e2m1[j]) <= std::abs(magnitude - e2m1[code])) code = j;
      if (x < 0 && code) code |= 8;
      packed[i / 2] |= code << (4 * (i % 2));
    }
  }
  return packed;
}

// QUANT_FORMATS.md q8_1 CPU rounding: roundf(x * (1/d)), halfway away from zero.
// A8 keeps d in FP32 after each row's run of signed codes.
inline std::vector<uint8_t> a8(const ggml_bf16_t *x, uint32_t rows, uint32_t width) {
  const uint32_t stride = width + width / 8;
  std::vector<uint8_t> packed(rows * stride);
  for (uint32_t r = 0; r < rows; ++r) {
    auto *row = &packed[r * stride];
    for (uint32_t start = 0; start < width; start += 32) {
      const auto *block = x + r * width + start;
      float peak = 0;
      for (uint32_t j = 0; j < 32; ++j) peak = std::max(peak, std::abs(ggml_bf16_to_fp32(block[j])));
      const float d = peak / 127.f;
      std::memcpy(row + width + start / 32 * sizeof(d), &d, sizeof(d));
      const float inverse = d ? 1.f / d : 0;
      for (uint32_t j = 0; j < 32; ++j) row[start + j] = int8_t(std::round(ggml_bf16_to_fp32(block[j]) * inverse));
    }
  }
  return packed;
}

}  // namespace nano_ref
