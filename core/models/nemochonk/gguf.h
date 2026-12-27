// Convert GGUF weights into the layouts Nano's kernels consume.
#pragma once

#include <span>
#include <string_view>

#include "load/gguf.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {

struct GgufBank {
  const GgufModel &file;
  uint32_t first_shard;
  bool nextn;
  std::vector<unsigned> blocks;
  std::string_view pattern;
  GgufBank(const GgufModel &file, uint32_t first_shard, std::string_view pattern);

  // Bind a checked logical tensor to its GGUF byte range, including a slice of a stacked matrix.
  void bind(const std::string &name, Weight &w) const;
};

// Rearrange a matrix of ggml MXFP4 blocks into adjacent-code and scale planes, in place.
void unpack_expert(std::span<uint8_t> matrix);

// Return the on-disk slice corresponding to [pos,pos+bytes) in the restored tensor.
// For GDP updates, request one (head, update) group at a time.
DiskSpan gguf_slice(const Weight &w, uint64_t pos, uint64_t bytes);
void restore_trunk(const Weight &w, std::span<const uint8_t> source, std::span<uint8_t> out);

}  // namespace engine::nemochonk
