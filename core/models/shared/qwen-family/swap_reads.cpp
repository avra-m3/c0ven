#include "models/shared/qwen-family/swap_reads.h"

#include <algorithm>
#include <cstring>

#include "models/shared/quant_ops.h"

namespace engine::qwen_family {

void SwapReads::run(std::span<const ExpertRead> reads, const ReadPriority &priority, Mode mode,
                    uint64_t jobs, const std::function<void(uint64_t)> &pack) {
  const uint64_t parts = 3 * reads.size();
  const uint64_t lanes = std::min<uint64_t>(parts, mode == Mode::blocking ? kWorkers : 2);
  std::atomic<uint64_t> next{0};
  reader_.pool().run(lanes + jobs, [&](uint64_t i) {
    if (i >= lanes) return pack(i - lanes);
    Buffer &buf = buffers_[i];
    for (uint64_t j; (j = next++) < parts;) {
      const auto &r = reads[j / 3];
      const auto &t = *r.tensors[j % 3];
      const uint64_t bytes = t.bytes / t.shape[2], offset = t.offset + r.expert * bytes;
      const uint64_t need = DirectReader::span(offset, bytes);
      if (need > buf.bytes) {
        buf.data = aligned_buffer(need);
        buf.bytes = need;
      }
      // Already admitted reads finish. A new matrix yields to a decode batch, never the other way round.
      priority.wait();
      const uint8_t *src = reader_.read_one(t.shard, offset, bytes, buf.data.get());
      const uint64_t gate = r.tensors[0]->bytes / r.tensors[0]->shape[2];
      if (j % 3 == 2)
        model_ops::write_down(r.piece + 2 * gate, src, t.shape[1], t.row_bytes(), r.down_parts);
      else
        std::memcpy(r.piece + (j % 3) * gate, src, bytes);
    }
  });
}

}  // namespace engine::qwen_family
