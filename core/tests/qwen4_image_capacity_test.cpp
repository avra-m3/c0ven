// The image encoder's window limit on one card at the prompt region sizes for these row counts.
#include "models/shared/qwen-family/vision_buffers.h"
#include "test_util.h"

int main() {
  using namespace engine::qwen_family::detail;
  VisionShape published{27, 1152, 4304, 16, 16, 2, 2048, 48, 1e-6f};
  published.validate();
  for (auto [rows, largest] : {std::pair{128u, 123u}, {512u, 492u}, {64u, 61u}}) {
    const uint64_t bytes[] = {rows * 8ull * (2048 * 2 * 2 + 512 * 2), rows * (8192ull + 4096 + 8192 + 4096) * 4};
    const uint64_t *regions[] = {bytes};
    const uint32_t windows = image_windows(published, rows - 2, 1, regions);
    EXPECT(windows == largest, "%u prompt rows: got %u windows, expected %u", rows, windows, largest);
    // A live move must still honour an image accepted by a wider group before the change.
    const auto promised = act_bytes(published, rows - 2, 1);
    uint64_t resized[] = {bytes[0], second_region(promised, bytes[0])};
    EXPECT(resized[1] > bytes[1] && carve(promised, nullptr, resized, nullptr), "lost a queued image");
    --resized[1];
    EXPECT(!carve(promised, nullptr, resized, nullptr), "retained unnecessary prompt scratch");
    EXPECT(second_region(act_bytes(published, windows, 1), bytes[0]) <= bytes[1], "unchanged layout grew");
  }
  const uint64_t empty[] = {0, 0};
  const uint64_t *regions[] = {empty};
  EXPECT(image_windows(published, 126, 1, regions) == 0, "empty regions cannot hold one window");

  VisionShape small{2, 96, 80, 4, 14, 3, 2560, 12, 1e-5f};
  small.validate();
  const auto act = act_bytes(small, 3, 2);
  EXPECT(small.head_stride() == 32 && small.ff_stride() == 96, "tile padding");
  EXPECT(act.pix == 18 * 588 * 2 && act.kv == 27 * 128 * 2, "two frames per local patch, global KV");
  EXPECT(act.y == 18 * 288 * 4 && act.h == 18 * 96 * 2, "QKV can exceed the FFN width");
  small.merge = 1;
  EXPECT(act_bytes(small, 1, 1).y == 2560 * 4, "the merger output can exceed the QKV width");
  small.heads = 9;
  try {
    small.validate();
    EXPECT(false, "a fractional head must fail");
  } catch (const std::runtime_error &) {
  }
}
