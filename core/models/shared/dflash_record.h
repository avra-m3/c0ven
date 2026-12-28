// DFlash 2 with FP16 or FP32 KV. Targets choose their module, capture, embedding, exchange and head.
#pragma once

#include "models/shared/dflash_runtime.h"
#include "ze/library.h"

namespace engine::shared {

using DflashHalfCard = DflashCardBuffers<uint16_t>;

struct DflashRecorder {
  ze::Library &lib;
  const DflashShape &shape;
  std::string module;
  uint32_t device, card, cards;  // device ordinal, rank and width within the last group
  bool trace = false;

  // The caller copies the plan and prepares feat (context) or h (block). Block leaves packed head rows in hn.
  // Exchange either through staged host memory or through local and remote ping-pong buffers. A single card
  // without staged memory reuses the convolution scratch. The first 2 * shape.layers * cards events are exchanges.
  template <class RingT>
  void record(ze::List &list, DflashCardBuffers<RingT> &buffers, uint32_t width, bool block,
              ze::EventPool &events, float *staged, float *local = nullptr, float *remote = nullptr) const;
};

}  // namespace engine::shared
