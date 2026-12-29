// Bind the model's prompt regions to the Qwen encoder and place its rows at image positions.
#include "models/shared/qwen-family/migration.h"

namespace engine::qwen_family {

void Runtime::set_images(uint32_t slot, const Image *images, uint32_t n) {
  if (slot >= opt_.slots) throw std::runtime_error("slot out of range");
  vision_.set_images(slot, {images, n}, opt_.max_ctx, images_[slot], blocks_[slot]);
}

std::array<uint32_t, 3> Runtime::position(uint32_t slot, uint32_t cell) const {
  return mrope_position(blocks_.at(slot), cell);
}

void Runtime::set_rope(uint32_t slot, uint32_t cell, bool check) {
  const auto &blocks = blocks_[slot];
  if (check && mrope_image_at(blocks, cell)) throw std::runtime_error("an image's tokens go through the prompt path");
  const uint32_t blk = cell / shape_.idx_block * shape_.idx_block;
  const auto p = mrope_position(blocks, blk);
  rope_[slot] = {mrope_delta(blocks, cell), blk, p[0], p[1], p[2], {0, 0, 0}};
}

void Runtime::load_vision(Transition *tx) {
  if (opt_.vision_path.empty()) return;
  qwen_family::check_vision_input(tmax_, shape_.embd);

  std::vector<qwen_family::VisionBinding> bindings;
  for (uint32_t c = 0; c < group_width(0); ++c) {
    Card &card = group_card(0, c);
    card.vc = std::make_unique<VisionCard>();
    bindings.push_back({card.dev, *card.vc, *card.up, card.pc->reg, card.pc->reg_bytes});
  }
  std::optional<Vision::Resident> old;
  if (tx) old.emplace(tx->source.vision_, *tx->source.rt_, tx->transfer);
  vision_.load(opt_, tmax_, shape_.embd, image_shape_, groups_.front().p2p, vision_module_, *rt_, bindings,
               old ? &*old : nullptr);
  if (tx)
    for (size_t i = 0; i < tx->source.blocks_.size(); ++i)
      for (auto &b : tx->source.blocks_[i])
        if (b.tokens() > vision_.limit() && tx->move.positions[i] != UINT32_MAX)
          throw std::invalid_argument("the target prompt buffers cannot hold an active image");
}

void Runtime::vision_slots() {
  if (!vision_.limit()) return;
  for (uint32_t c = 0; c < group_width(0); ++c) {
    Card &card = group_card(0, c);
    vision_.bind_slots(*rt_, *card.vc, card.pc->stage, card.pc->stage_slot);
  }
}

void Runtime::encode_image(const Image &im, float *out) {
  wait_commit();
  vision_.encode(im, out, *lib_, *pool_);
}

void Runtime::place_images(uint32_t slot, uint32_t pos0, uint32_t n, uint32_t row0) {
  if (images_[slot].empty()) return;
  wait_commit();
  vision_.place(slot, pos0, n, pembed_ + (size_t)row0 * shape_.embd, images_[slot], blocks_[slot], *lib_, *pool_);
}

}  // namespace engine::qwen_family
