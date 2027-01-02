// The image encoder's activations and their placement in the prompt regions.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "qwen-family/vision_sizes.h"
#include "models/shared/quant_ops.h"

namespace engine::qwen_family::detail {

inline constexpr uint32_t kFramesMax = 2;

struct VisionShape {
  uint32_t layers, d, ff, heads, side, merge, out, grid;
  float eps;

  uint32_t patches() const { return merge * merge; }
  uint32_t merged() const { return patches() * d; }
  uint32_t patch_bytes() const { return 3 * side * side; }
  uint32_t head() const { return d / heads; }
  uint32_t head_stride() const { return (head() + 15) / 16 * 16; }
  uint32_t qkv_stride() const { return heads * head_stride(); }
  uint32_t ff_stride() const { return (ff + 31) / 32 * 32; }

  void validate() const {
    // Bound products before forming row strides, event counts and byte sizes from untrusted metadata.
    if (!layers || !d || !ff || !heads || !side || !merge || !out || !grid ||
        std::max({layers, d, ff, heads, out, grid}) > 65535 || side > 256 || merge > 32 ||
        merged() > 65535 || !(eps > 0 && std::isfinite(eps)))
      throw std::runtime_error("invalid vision dimensions or layer norm epsilon");
    if (d % heads || head() % 4)
      throw std::runtime_error("vision heads need equal widths divisible by four for 2D RoPE");
    if (d % 32 || ff % 16)
      throw std::runtime_error("vision GEMM needs embedding_length divisible by 32 and feed_forward_length by 16");
  }
};

struct Act {
  uint64_t x, y, a, q, o, h, kv, pix;
};
inline Act act_bytes(const VisionShape &s, uint32_t windows, uint32_t cards) {
  const uint64_t local = (windows + cards - 1) / cards;
  const uint64_t rows = local * s.patches(), all = uint64_t(windows) * s.patches();
  // The same product buffer holds QKV, the up projection and both merger outputs.
  const auto y = std::max({rows * 3 * s.d, rows * s.ff, local * s.out});
  const auto h = std::max(rows * s.ff_stride(), local * s.merged());
  return {rows * s.d * 4, y * 4, rows * s.d * 2, rows * s.qkv_stride() * 2, rows * s.d * 2, h * 2,
          all * s.qkv_stride() * 2, rows * s.patch_bytes() * kFramesMax};
}

// Places the buffers in the two regions, first fit, the largest first; false when they do not fit.
// at, when given, receives y, h, k, v, x, q, a, o and pix in that order.
inline bool carve(const Act &s, uint8_t *const reg[2], const uint64_t reg_bytes[2], std::array<void **, 9> *at,
                  uint64_t *second = nullptr) {
  struct Want {
    uint64_t bytes;
    void **at;
  };
  const uint64_t bytes[9] = {s.y, s.h, s.kv, s.kv, s.x, s.q, s.a, s.o, s.pix};
  std::vector<Want> w;
  for (uint32_t i = 0; i < 9; i++) w.push_back({bytes[i], at ? (*at)[i] : nullptr});
  std::stable_sort(w.begin(), w.end(), [](const Want &p, const Want &q) { return p.bytes > q.bytes; });
  uint64_t used[2] = {0, 0};
  for (const Want &e : w) {
    const uint64_t b = model_ops::align256(e.bytes);
    int r = used[0] + b <= reg_bytes[0] ? 0 : used[1] + b <= reg_bytes[1] ? 1 : -1;
    if (r < 0) return false;
    if (e.at) *e.at = reg[r] + used[r];
    used[r] += b;
  }
  if (second) *second = used[1];
  return true;
}

// The first-fit order fills A independently of B's capacity. Size B for a window
// count already advertised to clients, without growing it to hold both regions.
inline uint64_t second_region(const Act &s, uint64_t first) {
  const uint64_t sizes[] = {first, UINT64_MAX};
  uint64_t used = 0;
  carve(s, nullptr, sizes, nullptr, &used);
  return used;
}

inline uint32_t image_windows(const VisionShape &s, uint32_t limit, uint32_t cards,
                              const uint64_t *const region_bytes[]) {
  for (uint32_t w = limit; w; --w) {
    const Act sizes = act_bytes(s, w, cards);
    if (std::all_of(region_bytes, region_bytes + cards,
                    [&](const uint64_t *b) { return carve(sizes, nullptr, b, nullptr); }))
      return w;
  }
  return 0;
}

}  // namespace engine::qwen_family::detail
