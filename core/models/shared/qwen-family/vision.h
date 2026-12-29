// Qwen image encoder and the prompt buffers a participating card lends it between chunks.
#pragma once

#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "api/model.h"
#include "load/gguf.h"
#include "models/shared/vision_weights.h"
#include "models/shared/reshard.h"
#include "models/shared/qwen-family/mrope.h"
#include "models/shared/qwen-family/vision_buffers.h"
#include "util/parallel.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace engine::qwen_family {

ImageShape image_shape_of(const std::map<std::string, GgufValue> &meta);

// Check before a binding borrows the buffers allocated only for the prompt path.
inline void check_vision_input(uint32_t chunk, uint32_t width) {
  if (chunk <= 2) throw std::runtime_error("images need the prompt path (prompt_chunk)");
  if (!width || width % 64) throw std::runtime_error("vision needs a positive text width divisible by 64");
}

// The image encoder on one card (vision.cpp). The small f32 tensors stay on the card; the 16-bit weights come from
// host memory a stage at a time (a layer, or a matrix of the merger) into two slots used in turn.
struct VisionCard {
  uint32_t dev = 0;
  float *wt = nullptr, *pbias = nullptr, *pos = nullptr;  // the patch embedding, W0 + W1 transposed; bias; table
  float *wt2 = nullptr;                                   // W0 transposed, then W1: a pair of video frames
  uint16_t *gelu = nullptr;                               // the GELU's fp16 table (vision.cpp, gelu_table)
  struct Layer {
    float *ln1w, *ln1b, *bqkv, *bout, *ln2w, *ln2b, *bup, *bdown;
  };
  std::vector<Layer> layers;
  float *post_w = nullptr, *post_b = nullptr, *b0 = nullptr, *b2 = nullptr;
  uint8_t *slot[2] = {};
  // Activations, in the prompt path's regions: rows of this card's patches, and K and V of every patch.
  float *x = nullptr, *y = nullptr;
  uint16_t *a = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *h = nullptr;
  uint8_t *pix = nullptr;
  std::unique_ptr<ze::List> list, copy;
};

struct VisionBinding {
  uint32_t dev;
  VisionCard &card;
  ze::List &upload;
  uint8_t *const *regions;
  const uint64_t *sizes;
};

class Vision {
 public:
  struct Resident {
    const Vision &source;
    ze::Runtime &rt;
    shared::Transfer &transfer;
  };
  // Bind in group order on load and wake. The model owns each card until sleep.
  void load(const Options &opt, uint32_t chunk, uint32_t width, ImageShape &image, bool p2p,
            const std::string &module, ze::Runtime &rt, std::span<const VisionBinding> bindings, const Resident *old = nullptr);
  void pack(ze::Runtime &rt, HostPool &host, const Options &opt, uint64_t slot_bytes, const Vision *old = nullptr);
  void unbind() {
    cards_.clear();
    invalidate();
  }
  void bind_regions(const VisionBinding &binding) const;
  uint64_t stage_slot() const;
  void bind_slots(VisionCard &card, uint8_t *stage, uint64_t slot_bytes) const;
  void encode(const Image &im, float *out, ze::Library &lib, Pool &pool);
  uint32_t limit() const { return vmax_tokens_; }
  uint64_t second_region_bytes(uint32_t cards, uint64_t first) const {
    return detail::second_region(detail::act_bytes(shape_, limit(), cards), first);
  }
  void set_images(uint32_t slot, std::span<const Image> images, uint32_t context,
                  std::vector<Image> &out, std::vector<ImageBlock> &positions);
  void place(uint32_t slot, uint32_t pos0, uint32_t n, float *dest, const std::vector<Image> &images,
             const std::vector<ImageBlock> &blocks, ze::Library &lib, Pool &pool);
  void invalidate() { venc_slot_ = -1; }

 private:
  const GgufTensor &tensor(const std::string &name, uint32_t type, const std::vector<uint64_t> &shape) const;
  std::shared_ptr<GgufModel> vgguf_;
  shared::VisionWeights weights_;
  detail::VisionShape shape_{};
  uint32_t vmax_tokens_ = 0;
  bool p2p_ = false;
  std::string module_, attention_;
  std::vector<VisionCard *> cards_;
  uint8_t *vpix_ = nullptr;
  uint32_t *vcount_ = nullptr;  // rows and windows for each card
  float *venc_ = nullptr;
  int64_t venc_slot_ = -1;
  size_t venc_index_ = 0;
  uint16_t *vk_host_ = nullptr, *vv_host_ = nullptr;  // pinned staging without peer access
  std::unique_ptr<ze::EventPool> vevents_;
};

}  // namespace engine::qwen_family
