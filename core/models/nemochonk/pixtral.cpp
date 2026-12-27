// Full image attention, gated feed-forward and patch merger for the Nano vision tower.
#include "models/nemochonk/pixtral.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "ggml-cpu.h"

namespace engine::nemochonk {
namespace {

using Rows = std::vector<float>;

void norm(Rows &x, uint32_t d, Pixtral::Weight scale) {
  for (size_t row = 0; row < x.size(); row += d) {
    float sum = 0;
    for (uint32_t i = 0; i < d; ++i) sum += x[row + i] * x[row + i];
    const float inv = 1.f / std::sqrt(sum / d + 1e-5f);
    for (uint32_t i = 0; i < d; ++i) x[row + i] *= inv * ggml_bf16_to_fp32(scale[i]);
  }
}

// Group consecutive patches so a worker reads a small tile of weights repeatedly from its cache.
Rows product(Pool &pool, const Rows &input, Pixtral::Weight weight, uint32_t cols, uint32_t rows) {
  const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_BF16)->vec_dot;
  std::vector<ggml_bf16_t> x(input.size());
  ggml_fp32_to_bf16_row(input.data(), x.data(), x.size());
  const uint32_t n = input.size() / cols;
  Rows result(size_t(n) * rows);
  constexpr uint32_t tile = 32;
  const uint32_t strips = (rows + tile - 1) / tile;
  pool.run(uint64_t((n + tile - 1) / tile) * strips, [&](uint64_t job) {
    const uint32_t r0 = (job % strips) * tile, t0 = (job / strips) * tile;
    for (uint32_t r = r0; r < std::min(r0 + tile, rows); ++r)
      for (uint32_t t = t0; t < std::min(t0 + tile, n); ++t)
        dot(cols, &result[size_t(t) * rows + r], 0, weight + size_t(r) * cols, 0, x.data() + size_t(t) * cols, 0, 1);
  });
  return result;
}

// Adjacent real/imaginary pairs. The first half of a head rotates by height with even frequencies,
// the second by width with odd frequencies. Patches stay in window order throughout attention.
Rows rotations(uint32_t n, uint32_t gw, uint32_t head) {
  Rows cs(size_t(n) * head);
  for (uint32_t p = 0; p < n; ++p) {
    const uint32_t y = (p / (2 * gw)) * 2 + (p / 2) % 2;
    const uint32_t x = (p / 4) % (gw / 2) * 2 + p % 2;
    for (uint32_t i = 0; i < head; i += 2) {
      const bool column = i >= head / 2;
      const uint32_t freq = 2 * (i % (head / 2)) + 2 * column;
      const float angle = (column ? x : y) * std::pow(10000.f, -float(freq) / head);
      cs[p * head + i] = std::cos(angle);
      cs[p * head + i + 1] = std::sin(angle);
    }
  }
  return cs;
}

void rotate(Rows &x, const Rows &cs, uint32_t head, uint32_t d) {
  for (size_t offset = 0; offset < x.size(); offset += head) {
    const auto *pair = cs.data() + (offset / d) * head;
    for (uint32_t i = 0; i < head; i += 2) {
      const float a = x[offset + i], b = x[offset + i + 1];
      x[offset + i] = a * pair[i] - b * pair[i + 1];
      x[offset + i + 1] = a * pair[i + 1] + b * pair[i];
    }
  }
}

Rows attention(Pool &pool, const Rows &x, uint32_t d, uint32_t heads, const Rows &cs, const Pixtral::Layer &l) {
  const uint32_t n = x.size() / d, head = d / heads;
  auto q = product(pool, x, l.q, d, d);
  auto k = product(pool, x, l.k, d, d);
  auto v = product(pool, x, l.v, d, d);
  rotate(q, cs, head, d);
  rotate(k, cs, head, d);
  const float scale = 1.f / std::sqrt(float(head));
  const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
  Rows result(x.size());
  pool.run(uint64_t(n) * heads, [&](uint64_t task) {
    const uint32_t h = (task % heads) * head;
    std::array<float, 4 * Pixtral::limit> scores;
    float peak = -INFINITY;
    for (uint32_t r = 0; r < n; ++r) {
      dot(head, &scores[r], 0, q.data() + task * head, 0, k.data() + size_t(r) * d + h, 0, 1);
      peak = std::max(peak, scores[r]);
    }
    float total = 0;
    auto *o = result.data() + task * head;
    for (uint32_t r = 0; r < n; ++r) {
      const float prob = std::exp((scores[r] - peak) * scale);
      total += prob;
      const auto *value = v.data() + size_t(r) * d + h;
      for (uint32_t i = 0; i < head; ++i) o[i] += prob * value[i];
    }
    for (uint32_t i = 0; i < head; ++i) o[i] /= total;
  });
  return result;
}

}  // namespace

std::vector<uint16_t> Pixtral::encode(const uint8_t *rgb, uint32_t gh, uint32_t gw, Pool &pool) const {
  const uint64_t patches = uint64_t(gh) * gw;
  if (!rgb || !gh || !gw || gh % 2 || gw % 2 || patches > 4 * limit || !width || !heads || width % (4 * heads))
    throw std::invalid_argument("invalid Pixtral grid or head width");
  constexpr float means[] = {.48145466f, .4578275f, .40821073f};
  constexpr float stds[] = {.26862954f, .26130258f, .27577711f};
  Rows input(patches * pixels);
  for (size_t i = 0; i < input.size(); ++i) {
    const size_t c = i / (patch * patch) % 3;
    input[i] = (rgb[i] / 255.f - means[c]) / stds[c];
  }
  auto x = product(pool, input, conv, pixels, width);
  norm(x, width, pre);
  const auto cs = rotations(patches, gw, width / heads);
  for (const auto &l : layers) {
    Rows a = x;
    norm(a, width, l.attn_norm);
    auto update = product(pool, attention(pool, a, width, heads, cs, l), l.out, width, width);
    for (size_t i = 0; i < x.size(); ++i) x[i] += update[i];
    a = x;
    norm(a, width, l.ffn_norm);
    auto gate = product(pool, a, l.gate, width, hidden);
    auto up = product(pool, a, l.up, width, hidden);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] *= up[i] / (1.f + std::exp(-gate[i]));
    update = product(pool, gate, l.down, hidden, width);
    for (size_t i = 0; i < x.size(); ++i) x[i] += update[i];
  }
  norm(x, width, post);
  // The merger reads four spatial neighbours of a channel before the next channel.
  Rows windows(x.size());
  for (size_t start = 0; start < x.size(); start += 4 * width)
    for (uint32_t c = 0; c < width; ++c)
      for (uint32_t i = 0; i < 4; ++i) windows[start + c * 4 + i] = x[start + i * width + c];
  auto merged = product(pool, windows, merger, width * 4, width);
  auto adapted = product(pool, merged, in, width, output);
  for (auto &z : adapted) z *= .5f * (1.f + std::tanh(.79788456f * z * (1.f + .044715f * z * z)));
  auto result = product(pool, adapted, out, output, output);
  std::vector<uint16_t> rows(result.size());
  for (size_t i = 0; i < rows.size(); ++i) rows[i] = ggml_fp32_to_bf16(result[i]).bits;
  return rows;
}

}  // namespace engine::nemochonk
