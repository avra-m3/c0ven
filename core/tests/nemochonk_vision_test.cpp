// The BF16 tower at a small width, and a piece crossing a row terminator.
#include "cpu/features.h"
#include "models/nemochonk/vision.h"
#include "test_util.h"

#include <stdexcept>

using engine::nemochonk::Pixtral;
using engine::nemochonk::Vision;

int main() {
  const auto shape = Vision::shape;
  EXPECT(engine::image_block_tokens(shape, 1, 4, 6) == 6, "six patches after merging");
  EXPECT(engine::image_span(shape, 1, 4, 6) == 8, "two row terminators");
  EXPECT(!engine::image_span(shape, 2, 4, 6), "no video");
  EXPECT(!engine::image_span(shape, 1, 112, 2), "grid side too long");
  EXPECT(!engine::image_span(shape, 1, 1, 2), "odd grid");
  const int32_t tokens[] = {10, 10, 10, 12, 10, 10, 10, 13};
  for (uint32_t i = 0; i < 8; ++i)
    EXPECT(engine::image_token_at(shape, 1, 4, 6, i) == tokens[i], "token %u", i);
  for (const auto tok : tokens) EXPECT(engine::is_media(shape, tok), "missed Nano media token %d", tok);
  EXPECT(!engine::is_media(shape, engine::kNoToken) && !engine::is_media(shape, 11), "non-media control");
  std::vector<int> piece(5, -1);
  Vision::spans({10, 1, 4, 6}, 11, 5, [&](uint32_t first, uint32_t src, uint32_t len) {
    for (uint32_t i = 0; i < len; ++i) piece.at(first + i) = int(src + i);
  });
  EXPECT(piece == std::vector<int>({1, 2, -1, 3, 4}), "separator must keep its embedding");

  Pixtral t;
  std::vector<uint8_t> input(8 * Pixtral::pixels);
  engine::Pool pool(2);
  t.width = 0;
  try {
    t.encode(input.data(), 2, 4, pool);
    EXPECT(false, "zero width");
  } catch (const std::invalid_argument &) {
  }

  if (const auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("the CPU lacks " + missing + ", which the tests' ggml build uses");
  t.width = t.output = t.hidden = 4;
  t.heads = 1;
  const auto one = ggml_fp32_to_bf16(1.f);
  const ggml_bf16_t scale[] = {one, one, one, one};
  ggml_bf16_t id[16]{}, conv[4 * Pixtral::pixels]{}, merge[64]{};
  const uint32_t rgb[] = {0, 196, 392, 393};
  for (uint32_t i = 0; i < 4; ++i) {
    id[i * 4 + i] = one;
    conv[i * Pixtral::pixels + rgb[i]] = one;
    merge[i * 16 + i * 4 + (i + 1) % 4] = one;
  }
  t.conv = conv;
  t.pre = t.post = scale;
  t.merger = merge;
  t.in = t.out = id;
  t.layers.push_back({scale, id, id, id, id, scale, id, id, id});
  for (size_t i = 0; i < input.size(); ++i) input[i] = uint8_t(57 * i + 98);
  const auto rows = t.encode(input.data(), 2, 4, pool);
  // NumPy float64, BF16-rounded dot inputs. Complex RoPE angles y and x/100.
  const float want[] = {-.109375f, 1.4140625f, .06347656f, 1.78125f, 1.859375f, .27539062f, -.16601562f, .7421875f};
  EXPECT(rows.size() == 8, "two output rows");
  for (size_t i = 0; i < rows.size(); ++i) {
    const float got = ggml_bf16_to_fp32({rows[i]});
    EXPECT(std::abs(got - want[i]) < .01f, "element %zu: %.6g expected %.6g", i, got, want[i]);
  }

  uint16_t stage[24]{};
  Vision vision(t, stage, 1);
  const engine::Image image{5, 1, 2, 4, input.data()};
  vision.set(0, {&image, 1});
  unsigned copies = 0;
  auto check = [&](size_t offset, const uint16_t *src, size_t bytes) {
    const size_t width = t.output;
    EXPECT(offset == (copies ? 0 : 3 * width), "wrong offset");
    EXPECT(bytes == (copies < 2 ? 3 : 2) * width * sizeof(uint16_t), "wrong size");
    if (copies < 2) {
      for (unsigned stream = 0; stream < 3; ++stream)
        EXPECT(std::equal(src + stream * width, src + (stream + 1) * width, rows.begin() + copies * width),
               "split projection stream %u", stream);
    } else if (copies == 2) {
      EXPECT(std::equal(rows.begin(), rows.end(), src), "last consumer missed cached rows");
    } else {
      EXPECT(!std::equal(rows.begin(), rows.end(), src), "last consumer retained rows");
    }
    ++copies;
  };
  vision.place(0, 4, 2, 3, true, check);
  // Change the source to distinguish cached rows from another pass through the encoder.
  std::fill(input.begin(), input.end(), 0);
  vision.place(0, 6, 1, 3, false, check);
  vision.place(0, 5, 2, 1, true, check);
  vision.place(0, 5, 2, 1, false, check);
  vision.clear();
  vision.place(0, 5, 2, 1, true, check);
  EXPECT(copies == 4, "wrong number of copies");
}
