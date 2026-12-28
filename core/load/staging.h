// Device uploads read a GGUF tensor once per staging interval, even across multiple row or column slices.
#pragma once

#include <unordered_map>

#include "load/direct.h"
#include "load/gguf.h"

namespace engine {

class TensorStage {
 public:
  // The descriptor must outlive the staging interval. Its shard indexes the reader's file list.
  const GgufTensor &read(const GgufTensor &t, DirectReader &reader) {
    if (auto it = staged_.find(&t); it != staged_.end()) return it->second.tensor;
    Entry entry{t, aligned_buffer(DirectReader::span(t.offset, t.bytes))};
    entry.tensor.data = reader.read(t.shard, t.offset, t.bytes, entry.buf.get());
    return staged_.emplace(&t, std::move(entry)).first->second.tensor;
  }

  void clear() { staged_.clear(); }

 private:
  struct Entry {
    GgufTensor tensor;
    AlignedBuffer buf;
  };
  std::unordered_map<const GgufTensor *, Entry> staged_;
};

}  // namespace engine
