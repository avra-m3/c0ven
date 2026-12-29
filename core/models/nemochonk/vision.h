// Pixtral projection and the row spans that replace token embeddings at prompt time.
#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <span>
#include <utility>

#include "api/model.h"
#include "load/direct.h"
#include "models/nemochonk/pixtral.h"
#include "models/nemochonk/weights.h"
#include "models/shared/vision_weights.h"

namespace engine {
class HostPool;
namespace ze {
class Runtime;
class Library;
}
}  // namespace engine

namespace engine::nemochonk {

// Header-only load plan. Each destination points into tower, which must remain in place until load completes.
struct VisionPlan {
  explicit VisionPlan(const std::string &path, Pixtral &tower, bool resident = false);
  std::vector<std::string> paths;
  std::vector<std::pair<Pixtral::Weight *, Weight>> tensors;
  std::vector<uint64_t> stages;  // patch projection, one per attention block, then merger and adapter
  uint64_t bytes = 0;  // BF16, after restoring the on-disk representation
};

struct PixtralDevice {
  ze::Runtime &rt;
  ze::Library &lib;
  uint64_t available;  // total usable bytes including the text model, excluding the reserve

  // Return no rows if transient scratch does not fit. The tower borrows the contiguous stage layout in weights.
  std::vector<uint16_t> encode(const Pixtral &t, const shared::VisionWeights &weights, const Image &im, Pool &workers) const;
};

class Vision {
 public:
  static constexpr ImageShape shape{10, kNoToken, Pixtral::pixels, 2, 12, 13, 110};
  static constexpr uint32_t limit = Pixtral::limit;

  Vision(ze::Runtime &rt, ze::Library &lib, HostPool &pool, const Options &opt, uint64_t slot_bytes,
         const Vision *old = nullptr);
  // A pre-bound tower borrows its weights and staging storage for the encoder's lifetime.
  Vision(Pixtral tower, std::span<uint16_t> stage, uint32_t slots)
      : tower_(std::move(tower)), workers_(0), stage_(stage), images_(slots) {}
  // Borrow each image's pixels until the next set on this slot or clear().
  void set(uint32_t slot, std::span<const Image> images);

  void clear() {
    for (auto &slot : images_) slot.clear();
  }

  // copy receives a BF16 offset, pinned source and byte count. Flush both cards before reusing the same rows.
  using Copy = std::function<void(size_t, const uint16_t *, size_t)>;
  void place(uint32_t slot, uint32_t pos, uint32_t n, uint32_t streams, bool last_consumer, const Copy &copy);

  // Intersection with a prompt piece. Yield piece offset, projected offset and length, all in tokens.
  template <class F>
  static void spans(const Image &im, uint32_t pos, uint32_t n, F emit) {
    const uint32_t cols = im.grid_w / shape.merge;
    for (uint32_t y = 0; y < im.grid_h / shape.merge; ++y) {
      const uint32_t first = im.first + y * (cols + 1);
      const uint32_t lo = std::max(pos, first), hi = std::min(pos + n, first + cols);
      if (lo < hi) emit(lo - pos, y * cols + (lo - first), hi - lo);
    }
  }

 private:
  std::optional<PixtralDevice> device_;
  shared::VisionWeights weights_;
  AlignedBuffer fallback_;
  Pixtral tower_;
  Pool workers_;
  std::span<uint16_t> stage_;
  struct Projection {
    Image im;
    std::vector<uint16_t> rows;
  };
  std::vector<std::vector<Projection>> images_;
};

}  // namespace engine::nemochonk
