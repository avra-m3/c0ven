// Products for a recorded prompt width. Idle names the scratch region free during this pass.
#pragma once

#include "models/shared/qwen-family/card.h"

namespace engine::qwen_family {

struct Runtime::PromptGemm {
  Runtime &model;
  Card &card;
  ze::List &list;
  uint32_t width;

  struct Weight {
    const uint16_t *data;
    uint32_t n, k;
    const Mat *quant = nullptr;

    Weight(const Mat &m) : data(nullptr), n(m.rows), k(m.K), quant(&m) {}
    Weight(const uint16_t *p, uint32_t n, uint32_t k) : data(p), n(n), k(k) {}
  };
  struct Output {
    void *data;
    uint32_t stride;
    bool half;
    // When writing an exchange, the peer needs only [first, last) of the rows.
    uint16_t *peer = nullptr;
    ze_event_handle_t signal = nullptr;
    uint32_t first = 0, last = 0;

    Output(float *p, uint32_t ld = 0) : data(p), stride(ld), half(false) {}
    Output(uint16_t *p, uint16_t *other = nullptr, ze_event_handle_t ready = nullptr,
           uint32_t begin = 0, uint32_t end = UINT32_MAX)
        : data(p), stride(0), half(true), peer(other), signal(ready), first(begin), last(end) {}
  };

  void operator()(Idle idle, Weight w, const uint16_t *x, Output out, uint32_t tm = 8, uint32_t tn = 2,
                  uint32_t sg = 4, const uint32_t *count = nullptr, uint32_t rows = 0) const;
  void mix(const Layer &layer, uint32_t pass, bool normed, uint32_t block, uint32_t r0, uint32_t r1,
           const uint32_t *count, PromptCard *peer) const;
};

}  // namespace engine::qwen_family
