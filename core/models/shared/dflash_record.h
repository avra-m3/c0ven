// DFlash 2 with FP16 KV. Targets choose their module, capture, embedding, exchange and head.
#pragma once

#include "models/shared/dflash_runtime.h"
#include "ze/library.h"

namespace engine::shared {

// Pinned plans and candidate rows survive a sleep. One exchange event per sender, then the
// context fences and (for a sharded embedding) the embedding fences.
struct DflashHostBuffers {
  enum class Input { host, sharded };
  const uint32_t cards, k, context_event, embed_event;
  ze::EventPool events;
  DraftPlan *ctx, *block;
  uint32_t *indices, *counts;
  float *values, *embed = nullptr, *staged = nullptr;

  DflashHostBuffers(ze::Runtime &rt, const DflashShape &shape, uint32_t width, uint32_t top,
                    Input input, bool peer = false);
  ze_event_handle_t ready(uint32_t c) const { return events[context_event * cards + c]; }

  template <class Fill, class Context, class Block>
  DfCandidates submit(const DflashPassConfig &cfg, std::span<const DfBlock> blocks, const DraftVocab &vocab,
                      Fill fill, Context context_list, Block block_list) {
    const DflashCandidateView cand{vocab, cards, k, indices, values, counts};
    return df_submit_pass(cfg, ctx->nrows, *block, blocks, cand, fill, [&](bool empty) { prepare(empty); },
                          context_list, block_list, [&](auto contexts, auto submitted) { cancel(contexts, submitted); });
  }

 private:
  void prepare(bool empty);
  void cancel(std::span<ze::List *> contexts, std::span<ze::List *> blocks) noexcept;
};

struct DflashRecorder {
  ze::Library &lib;
  const DflashShape &shape;
  std::string module;
  uint32_t device, card, cards;  // device ordinal, rank and width within the last group
  bool trace = false;

  // The caller copies the plan and prepares feat (context) or h (block). Block leaves packed head rows in hn.
  // Exchange either through staged host memory or through local and remote ping-pong buffers. A single card
  // reuses the convolution scratch. The first 2 * shape.layers * cards events are exchanges.
  void record(ze::List &list, DflashCardBuffers &buffers, uint32_t width, bool block,
              ze::EventPool &events, float *staged, float *local = nullptr, float *remote = nullptr) const;
  // Project packed prompt suffixes. Scratch has rows x max(embd, 2 * nkv * head_dim) floats and rows x embd BF16.
  void prompt(ze::List &list, DflashCardBuffers &buffers, const PromptPlan *packed, uint32_t rows,
              const uint16_t *features, float *scratch, uint16_t *normalized) const;
};

}  // namespace engine::shared
