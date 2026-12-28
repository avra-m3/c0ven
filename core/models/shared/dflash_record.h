// DFlash 2 with FP16 KV. Targets choose their module, capture, embedding, exchange and head.
#pragma once

#include "models/shared/dflash_runtime.h"
#include "ze/library.h"

namespace engine::shared {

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
