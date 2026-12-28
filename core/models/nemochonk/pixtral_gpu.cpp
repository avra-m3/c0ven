// Pixtral on card zero. The two weight slots and all activations live only for one image.
#include "models/nemochonk/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

#include "models/shared/align.h"
#include "models/shared/kernel_layout.h"
#include "ze/library.h"

namespace engine::nemochonk {
namespace {

struct Release {
  ze::Runtime &rt;
  void operator()(uint8_t *p) const { rt.release(p, "Pixtral scratch"); }
};

// A failed append can leave either immediate list reading the image buffers.
struct Drain {
  ze::List &compute, &copy;
  bool finished = false;
  void finish() {
    compute.synchronize();
    copy.synchronize();
    finished = true;
  }
  ~Drain() {
    if (finished || ze::queue_stuck()) return;
    try {
      finish();
    } catch (...) {
      ze::mark_stuck();
    }
  }
};

}  // namespace

std::vector<uint16_t> PixtralDevice::encode(const Pixtral &t, const shared::VisionWeights &weights, const Image &im,
                                            Pool &workers) const {
  const auto count = image_block_tokens(Vision::shape, im.frames, im.grid_h, im.grid_w);
  if (!im.pixels || !count || count > t.limit || t.layers.empty())
    throw std::invalid_argument("invalid Pixtral input");
  const uint32_t n = im.grid_h * im.grid_w, rows = n / 4;
  const uint32_t d = t.width, h = t.hidden, e = t.output;
  constexpr uint32_t head = 128;
  static_assert(Pixtral::limit * 4 <= 4096);  // pix_attention's local score array
  if (!d || d % 256 || uint64_t(t.heads) * head != d || !h || h % 128 || !e || e % 128)
    throw std::invalid_argument("unsupported Pixtral kernel dimensions");
  constexpr uint32_t pitch = (Pixtral::pixels + 31) / 32 * 32;
  const uint32_t depth = t.layers.size();
  // QKV and gate/up products reuse the same two regions. The patch projection
  // needs a padded filter even when there is only one spatial window.
  const auto slot = shared::align256(weights.largest());
  const auto residual = shared::align256(n * d * 4ull);
  const auto act = shared::align256(2ull * n * std::max({3 * d, h, pitch, e / 4}));
  const auto scratch = shared::align256(std::max(2ull * pitch * d, 4ull * n * std::max({3 * d, 2 * h, e / 4})));
  const auto angles = shared::align256(n * head * 4ull);
  const auto bytes = 2 * slot + residual + act + scratch + angles;
  if (available < bytes || rt.device_bytes(0) > available - bytes) return {};
  if (ze::queue_stuck()) throw std::runtime_error("cannot encode an image on a stuck queue");

  using Buffer = std::unique_ptr<uint8_t, Release>;
  Buffer device(nullptr, Release{rt}), host(nullptr, Release{rt});
  const auto io = shared::align256(std::max(2ull * n * pitch, 2ull * rows * e));
  try {
    device.reset(static_cast<uint8_t *>(rt.alloc_device(0, bytes)));
    host.reset(static_cast<uint8_t *>(rt.alloc_host(io + angles + 256)));
  } catch (const std::runtime_error &error) {
    if (ze::queue_stuck()) throw;
    std::fprintf(stderr, "engine: Pixtral scratch unavailable: %s; using CPU\n", error.what());
    return {};
  }
  auto *x = reinterpret_cast<float *>(device.get() + 2 * slot);
  auto *a = reinterpret_cast<uint16_t *>(device.get() + 2 * slot + residual);
  auto *y = reinterpret_cast<float *>(device.get() + 2 * slot + residual + act);
  auto *cs = reinterpret_cast<float *>(device.get() + bytes - angles);
  auto *counts = reinterpret_cast<uint32_t *>(host.get() + io + angles);
  counts[0] = n;
  counts[1] = rows;
  auto *input = reinterpret_cast<ggml_bf16_t *>(host.get());
  workers.run(n, [&](size_t r) {
    for (uint32_t i = 0; i < pitch; ++i) {
      const auto c = i / (t.patch * t.patch);
      const float pixel = i < t.pixels ? (im.pixels[r * t.pixels + i] / 255.f - t.means[c]) / t.stds[c] : 0.f;
      input[r * pitch + i] = ggml_fp32_to_bf16(pixel);
    }
  });
  const auto rotations = Pixtral::rotations(n, im.grid_w, head);
  std::memcpy(host.get() + io, rotations.data(), rotations.size() * 4);

  ze::EventPool events(rt, 2 * (depth + 2));
  ze::List q(rt, 0, ze::List::immediate), copy(rt, 0, ze::List::immediate, true);
  Drain drain{q, copy};
  const auto ready = [&](uint32_t s) { return events[2 * s]; };
  const auto done = [&](uint32_t s) { return events[2 * s + 1]; };
  auto stage = [&](uint32_t s) {
    const auto *src = weights.source(
        s, 0, 1,
        [&](uint32_t prev, uint32_t) {
          const auto r = zeEventHostSynchronize(ready(prev), 60'000'000'000ull);
          if (r != ZE_RESULT_SUCCESS) ze::mark_stuck();
          ZE_CHECK(r);
        },
        [&](uint8_t *dst, const uint8_t *data, uint64_t size) {
          constexpr uint64_t chunk = 1 << 20;
          workers.run((size + chunk - 1) / chunk, [&](uint64_t i) {
            const auto at = i * chunk;
            std::memcpy(dst + at, data + at, std::min(chunk, size - at));
          });
        });
    if (s >= 2) copy.wait({done(s - 2)});
    copy.copy(device.get() + (s % 2) * slot, src, weights.bytes(s), ready(s));
  };
  uint32_t current = 0;
  const auto weight = [&](Pixtral::Weight w) {
    const auto offset = reinterpret_cast<const uint8_t *>(w) - weights.at(current);
    return device.get() + (current % 2) * slot + offset;
  };
  auto kernel = [&](const char *name) { return lib.get(0, "pixtral", name); };
  auto product = [&](const void *w, uint32_t out, uint32_t in, const void *src, float *dst) {
    const bool merged = current == depth + 1;
    const auto rows_here = merged ? rows : n;
    const auto g = kernel_layout::select_nano_gemm(lib.arch(0), out, in, rows_here);
    q.launch(lib.get(0, g.module, g.kernel),
             {w, out, in, in, src, in, counts + merged, dst, out, 0u, 0u, 1.f, (uint16_t *)nullptr, g.band, 0u, 0u},
             g.groups_n(out), g.groups_t(rows_here), 1, g.local_x);
  };
  auto norm = [&](Pixtral::Weight w, uint32_t mode) {
    q.launch(kernel("pix_norm"), {x, weight(w), d, mode, a}, n, 1, 1, 128);
  };
  auto convert = [&](uint32_t width, uint32_t gelu) {
    q.launch(kernel("pix_convert"), {y, gelu, a}, rows * width / 128, 1, 1, 128);
  };

  // Append a slot's reuse only after the list that signals its last reader has been submitted.
  stage(0);
  stage(1);
  q.copy(a, input, size_t(n) * pitch * 2);
  q.copy(cs, host.get() + io, rotations.size() * 4);
  q.wait({ready(0)});
  q.launch(kernel("pix_pad"), {weight(t.conv), t.pixels, pitch, y}, d * pitch / 128, 1, 1, 128);
  product(y, d, pitch, a, x);
  norm(t.pre, 0);
  q.signal(done(0));
  for (const auto &layer : t.layers) {
    ++current;
    stage(current + 1);
    q.wait({ready(current)});
    norm(layer.attn_norm, 1);
    product(weight(layer.q), 3 * d, d, a, y);
    q.launch(kernel("pix_rope"), {y, cs, d, head}, d / 256, n, 1, 128);
    q.launch(kernel("pix_attention"), {y, n, d, 1.f / std::sqrt(float(head)), a}, n, t.heads, 1, 128);
    product(weight(layer.out), d, d, a, y);
    q.launch(kernel("pix_add"), {x, y}, n * d / 128, 1, 1, 128);
    norm(layer.ffn_norm, 1);
    product(weight(layer.gate), 2 * h, d, a, y);
    q.launch(kernel("pix_gate"), {y, h, a}, h / 128, n, 1, 128);
    product(weight(layer.down), d, h, a, y);
    q.launch(kernel("pix_add"), {x, y}, n * d / 128, 1, 1, 128);
    q.signal(done(current));
  }
  ++current;
  q.wait({ready(current)});
  norm(t.post, 2);
  product(weight(t.merger), d, 4 * d, a, y);
  convert(d, 0);
  product(weight(t.in), e, d, a, y);
  convert(e, 1);
  product(weight(t.out), e, e, a, y);
  convert(e, 0);
  std::vector<uint16_t> output(size_t(rows) * e);
  q.copy(host.get(), a, output.size() * 2);
  drain.finish();
  std::memcpy(output.data(), host.get(), output.size() * 2);
  return output;
}

}  // namespace engine::nemochonk
