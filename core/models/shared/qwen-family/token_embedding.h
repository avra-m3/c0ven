// CPU token lookups for the prompt, target and drafters share one copy across wakes.
#pragma once

#include <algorithm>
#include <cstring>

#include "load/direct.h"
#include "load/gguf.h"
#include "util/host_pool.h"

namespace engine::qwen_family {

inline GgufTensor token_embedding(const GgufModel &model, HostPool &pool, DirectReader &reader) {
  auto t = model.tensor("token_embd.weight");
  auto *dst = pool.claim_padding(HostPoolTag::kv, t.bytes);
  if (!dst) return t;

  // Bound the ordinary staging buffer even for large vocabularies.
  constexpr uint64_t chunk = 16 * DirectReader::kPiece;
  auto buf = aligned_buffer(chunk + 2 * DirectReader::kAlign);
  for (uint64_t off = 0; off < t.bytes; off += chunk) {
    const uint64_t n = std::min(chunk, t.bytes - off);
    std::memcpy(dst + off, reader.read(t.shard, t.offset + off, n, buf.get()), n);
  }
  t.data = dst;
  return t;
}

}  // namespace engine::qwen_family
