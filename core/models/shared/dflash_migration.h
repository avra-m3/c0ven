// Committed K/V rings and exact BF16 weight bands survive a change of last group.
#pragma once

#include "models/shared/dflash_runtime.h"
#include "models/shared/drain.h"

namespace engine::shared {

struct DraftOwner {
  const DflashCardBuffers &card;
  ze::List *up;
};

template <class Runtime>
void df_rebind_selector(DflashSelector &target, DflashSelector &source, Runtime &rt, Drain &drain) {
  if (!source.rank) return;
  target.rank = source.rank;
  target.top_k = source.top_k;
  target.projected = static_cast<float *>(rt.alloc_host(size_t(STEP_MAX_ROWS) * target.rank * sizeof(float)));
  // Only reranking needs the immutable codebooks. The source owns both until
  // publication; a refused move must leave its next proposal usable.
  drain.adopt([&target, &source]() noexcept {
    target.predecessor.swap(source.predecessor);
    target.successor.swap(source.successor);
  });
}

template <class Upload>
void df_rebind(DflashCardBuffers &D, const DflashShape &s, uint32_t c, uint32_t C, uint32_t slots, Upload upload,
               ze::List &list, std::span<const DraftOwner> old, Transfer &copy) {
  df_dimensions(D, s, c, C, slots);
  const size_t E = s.embd, q = s.heads * s.head_dim, k = s.kv_heads * s.head_dim;
  auto clone = [&]<typename T>(T *p, size_t n) {
    auto *dst = static_cast<T *>(upload(nullptr, n * sizeof(T)));
    copy.copy({&list, dst}, {old[0].up, p}, n * sizeof(T));
    return dst;
  };
  const auto &from = old[0].card;
  if (!c && s.selector_rank) D.projection = clone(from.projection, s.selector_rank * E);
  D.fc = clone(from.fc, s.feat_dim() * E);
  D.norm = clone(from.norm, E);
  D.hnorm = clone(from.hnorm, E);
  for (uint32_t i = 0; i < s.layers; ++i) {
    const auto &a = from.layers[i];
    auto &b = D.layers[i];
    auto split = [&](auto field, size_t width, size_t rows = 1, size_t offset = 0) {
      std::vector<Stripe> parts;
      for (const auto &o : old)
        parts.push_back({{o.up, (o.card.layers[i].*field) + offset / old.size()}, 2 * width / old.size()});
      const size_t n = width / C;
      if (!(b.*field)) b.*field = static_cast<uint16_t *>(upload(nullptr, 2 * n * rows));
      copy.stripes({&list, (b.*field) + offset / C}, parts, 2 * c * n, 2 * n, rows);
    };
    b.in_norm = clone(a.in_norm, E);
    b.post_norm = clone(a.post_norm, E);
    b.qn = clone(a.qn, s.head_dim);
    b.kn = clone(a.kn, s.head_dim);
    b.abase = clone(a.abase, s.conv_base_elements());
    b.mbase = clone(a.mbase, s.conv_base_elements());
    b.akp = clone(a.akp, s.kp_dim() * E);
    b.mkp = clone(a.mkp, s.kp_dim() * E);
    using L = DflashCardBuffers::Layer;
    b.qkv = static_cast<uint16_t *>(upload(nullptr, 2 * (q + 2 * k) * E / C));
    split(&L::qkv, q * E);
    split(&L::qkv, k * E, 2, q * E);
    split(&L::o, q, E);
    split(&L::gu, s.ff * E, 2);
    split(&L::down, s.ff, E);
    split(&L::rk, k, size_t(slots) * s.ring_len());
    split(&L::rv, k, size_t(slots) * s.ring_len());
  }
  df_scratch(D, s, upload);
}

}  // namespace engine::shared
