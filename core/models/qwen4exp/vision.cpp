// Bind the model's prompt regions to the Qwen encoder and place its rows at image positions.
#include "models/qwen4exp/model_impl.h"
#include "models/qwen4exp/vision_sizes.h"

namespace engine::qwen4exp {

void Model::set_images(uint32_t slot, const Image *images, uint32_t n) {
  if (slot >= opt_.slots) throw std::runtime_error("slot out of range");
  vision_.set_images(slot, {images, n}, opt_.max_ctx, images_[slot], blocks_[slot]);
}

std::array<uint32_t, 3> Model::position(uint32_t slot, uint32_t cell) const {
  return mrope_position(blocks_.at(slot), cell);
}

void Model::set_rope(uint32_t slot, uint32_t cell, bool check) {
  const auto &blocks = blocks_[slot];
  if (check && mrope_image_at(blocks, cell)) throw std::runtime_error("an image's tokens go through the prompt path");
  const uint32_t blk = cell / shape_.idx_block * shape_.idx_block;
  const auto p = mrope_position(blocks, blk);
  rope_[slot] = {mrope_delta(blocks, cell), blk, p[0], p[1], p[2], {0, 0, 0}};
}

void Model::load_vision() {
  if (opt_.vision_path.empty()) return;
  qwen_family::check_vision_input(tmax_, shape_.embd);
  if (shape_.embd != V_OUT) throw std::runtime_error("wrong text embedding width for the vision encoder");
  std::vector<qwen_family::VisionBinding> bindings;
  for (uint32_t c = 0; c < group_width(0); ++c) {
    Card &card = group_card(0, c);
    card.vc = std::make_unique<VisionCard>();
    bindings.push_back({card.dev, *card.vc, *card.up, card.pc->reg, card.pc->reg_bytes});
  }
  vision_.load(opt_, tmax_, shape_.embd, groups_[0].p2p, "qwen4exp_vision", "qwen4exp_vision_attn",
               *rt_, bindings);
}

void Model::vision_slots() {
  if (!vision_.limit()) return;
  for (uint32_t c = 0; c < group_width(0); ++c) {
    Card &card = group_card(0, c);
    vision_.bind_slots(*rt_, *card.vc, card.pc->stage, card.pc->stage_slot);
  }
}

void Model::encode_image(const Image &im, float *out) {
  wait_commit();
  vision_.encode(im, out, *lib_, *pool_);
}

void Model::place_images(uint32_t slot, uint32_t pos0, uint32_t n, uint32_t row0) {
  if (images_[slot].empty()) return;
  wait_commit();
  vision_.place(slot, pos0, n, pembed_ + (size_t)row0 * shape_.embd, images_[slot], blocks_[slot], *lib_, *pool_);
}

}  // namespace engine::qwen4exp
