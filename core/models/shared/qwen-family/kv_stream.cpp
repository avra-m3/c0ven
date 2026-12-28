// The model's recorded steps use a ring of resident KV pages.
#include <algorithm>

#include "model_impl.h"
#include "models/shared/kv_stream.h"

namespace engine::QWEN_MODEL {

using namespace detail;

void Model::init_kv_host(bool first) {
  if (!kv_res_) return;
  const size_t slots_h = (size_t)page_classes_ * shape_.attn_layers() * 2;
  if (first) {
    kv_host_.assign(slots_h, nullptr);
    HostSlab *slab = nullptr;
    uint64_t total_kv_bytes = 0;
    for (const auto &card : cards_) {
      const uint64_t row_bytes = (uint64_t)card->nkv * shape_.kv_head_bytes();
      const uint64_t layer_bytes = (uint64_t)kv_pages_ * KV_PAGE_CELLS * row_bytes;
      for (uint32_t l = card->l0; l < card->l1; l++)
        if (card->layers[l].attn) total_kv_bytes += 2 * layer_bytes;
    }
    slab = shared::init_kv_host(*host_pool_, total_kv_bytes, opt_.kv_huge_bytes,
                                opt_.huge_fallback_bytes, host_poll_);
    if (slab) {
      kv_staged_ = true;
      for (const auto &card : cards_) {
        const uint64_t layer_bytes = (uint64_t)kv_pages_ * KV_PAGE_CELLS * card->nkv * shape_.kv_head_bytes();
        for (uint32_t l = card->l0; l < card->l1; l++) {
          const Layer &L = card->layers[l];
          if (!L.attn) continue;
          const size_t h = ((size_t)card->c * shape_.attn_layers() + L.idx) * 2;
          // Only the CPU reads this slab. Each KV page spans whole cache lines; the plan allows no padding.
          kv_host_[h] = slab->carve(layer_bytes, 64);
          kv_host_[h + 1] = slab->carve(layer_bytes, 64);
        }
      }
      kvs_req_stride_ = ((2 + kvs_max_miss(shape_) + 15) / 16) * 16;
      dec_kv_out_k_.resize(ncards_);
      dec_kv_out_v_.resize(ncards_);
      kvs_req_.assign(ncards_, nullptr);
      kvs_ans_.assign(ncards_, nullptr);
      kvs_stage_k_.assign(ncards_, nullptr);
      kvs_stage_v_.assign(ncards_, nullptr);
      p_kv_flush_host_.resize(ncards_);
      p_kv_tile_k_.resize(ncards_);
      p_kv_tile_v_.resize(ncards_);
      p_short_cells_.assign(ncards_, nullptr);
      p_short_ncells_.assign(ncards_, nullptr);
      p_short_k_.assign(ncards_, nullptr);
      p_short_v_.assign(ncards_, nullptr);
      const size_t short_rows = (size_t)PROMPT_MAX_RUNS * PROMPT_SHORT_RUN;
      for (uint32_t d = 0; d < ncards_; d++) {
        const Card &card = *cards_[d];
        const uint64_t row_bytes = (uint64_t)card.nkv * shape_.kv_head_bytes();
        const uint64_t page_bytes = KV_PAGE_CELLS * row_bytes;
        dec_kv_out_k_[d].assign(shape_.attn_layers(), nullptr);
        dec_kv_out_v_[d].assign(shape_.attn_layers(), nullptr);
        for (uint32_t l = card.l0; l < card.l1; l++) {
          const Layer &L = card.layers[l];
          if (!L.attn) continue;
          dec_kv_out_k_[d][L.idx] = static_cast<uint8_t *>(rt_->alloc_host((size_t)STEP_MAX_ROWS * row_bytes));
          dec_kv_out_v_[d][L.idx] = static_cast<uint8_t *>(rt_->alloc_host((size_t)STEP_MAX_ROWS * row_bytes));
        }
        const size_t req_bytes = (size_t)shape_.attn_layers() * kvs_req_stride_ * 4;
        kvs_req_[d] = static_cast<uint32_t *>(rt_->alloc_host(req_bytes));
        std::memset(kvs_req_[d], 0, req_bytes);
        const size_t ans_bytes = (size_t)shape_.attn_layers() * 64;
        kvs_ans_[d] = static_cast<uint32_t *>(rt_->alloc_host(ans_bytes));
        std::memset(kvs_ans_[d], 0, ans_bytes);
        kvs_stage_k_[d] = static_cast<uint8_t *>(rt_->alloc_host((size_t)kvs_max_miss(shape_) * page_bytes));
        kvs_stage_v_[d] = static_cast<uint8_t *>(rt_->alloc_host((size_t)kvs_max_miss(shape_) * page_bytes));
        if (tmax_ > 0) {
          for (int slot = 0; slot < 2; slot++) {
            p_kv_flush_host_[d][slot] = static_cast<uint8_t *>(rt_->alloc_host((size_t)2 * tmax_ * row_bytes));
            p_kv_tile_k_[d][slot] = static_cast<uint8_t *>(rt_->alloc_host((size_t)kKvTileTokens * row_bytes));
            p_kv_tile_v_[d][slot] = static_cast<uint8_t *>(rt_->alloc_host((size_t)kKvTileTokens * row_bytes));
          }
          p_short_cells_[d] = static_cast<uint32_t *>(rt_->alloc_host(short_rows * shape_.idx_cells() * 4));
          p_short_ncells_[d] = static_cast<uint32_t *>(rt_->alloc_host(short_rows * 4));
          p_short_k_[d] = static_cast<uint8_t *>(rt_->alloc_host(short_rows * shape_.idx_cells() * row_bytes));
          p_short_v_[d] = static_cast<uint8_t *>(rt_->alloc_host(short_rows * shape_.idx_cells() * row_bytes));
        }
      }
      if (tmax_ > 0) {
        const uint32_t W = page_classes_;
        pevents_ = std::make_unique<ze::EventPool>(
            *rt_, pev_base() + 4 * shape_.attn_layers() * W +
                      2 * shape_.attn_layers() * PROMPT_MAX_RUNS * kv_tiles_ * W);
      }
    } else {
      for (const auto &card : cards_) {
        const uint64_t layer_bytes = (uint64_t)kv_pages_ * KV_PAGE_CELLS * card->nkv * shape_.kv_head_bytes();
        for (uint32_t l = card->l0; l < card->l1; l++) {
          const Layer &L = card->layers[l];
          if (!L.attn) continue;
          const size_t h = ((size_t)card->c * shape_.attn_layers() + L.idx) * 2;
          kv_host_[h] = static_cast<uint8_t *>(rt_->alloc_host(layer_bytes));
          kv_host_[h + 1] = static_cast<uint8_t *>(rt_->alloc_host(layer_bytes));
        }
      }
    }
  }
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      Layer &L = card->layers[l];
      if (!L.attn) continue;
      const size_t h = ((size_t)card->c * shape_.attn_layers() + L.idx) * 2;
      L.khost = kv_host_[h];
      L.vhost = kv_host_[h + 1];
    }
  }
}

void Model::flush_dec_kv(uint32_t dev, uint32_t l, const StepIn *rows, uint32_t n) {
  Card &card = *cards_[dev];
  Layer &L = card.layers[l];
  const uint64_t row_bytes = (uint64_t)card.nkv * shape_.kv_head_bytes();
  const uint8_t *sk = dec_kv_out_k_[dev][L.idx];
  const uint8_t *sv = dec_kv_out_v_[dev][L.idx];
  for (uint32_t r = 0; r < n; r++) {
    const uint32_t page = ptab_host_[(size_t)rows[r].slot * npp_ + rows[r].pos / KV_PAGE_CELLS];
    const uint64_t cell = kv_cell(page, rows[r].pos);
    std::memcpy(L.khost + cell * row_bytes, sk + (size_t)r * row_bytes, row_bytes);
    std::memcpy(L.vhost + cell * row_bytes, sv + (size_t)r * row_bytes, row_bytes);
  }
}


// The ring's size on the cards (kst[4]) set to R: shrinking, kvs_trim frees the slots from R up first, and the steps
// claim again (kvs_to_). Between steps.
void Model::ring_resize(uint32_t R) {
  if (!kv_res_ || R == ring_level_) return;
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (!L.attn) continue;
      card->up->launch(kernel(card->dev, layer_module_, "kvs_trim"), {L.where, L.spage, L.ref, L.kst, R}, 1, 1, 1, 1024);
    }
    card->up->synchronize();
  }
  if (R < ring_level_) std::fill(kvs_to_.begin(), kvs_to_.end(), 0);
  ring_level_ = R;
}

void Model::kvs_drop(uint32_t slot, uint32_t pages) {
  if (!kv_res_ || slot >= opt_.slots || pages == 0) return;
  wait_commit();
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (!L.attn) continue;
      card->up->launch(kernel(card->dev, layer_module_, "kvs_drop"),
                       {card->ptab, npp_, kv_pages_, slot, pages, L.where, L.spage, L.ref}, 64, 1, 1, 256);
    }
    card->up->synchronize();
  }
  std::fill(kvs_to_.begin(), kvs_to_.end(), 0);  // the table may name another slot's pages past the slot's own
}

}  // namespace engine::QWEN_MODEL
