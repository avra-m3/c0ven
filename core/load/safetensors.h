// Indexed safetensors. Only the index and shard headers are read.
#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "load/backing.h"
#include "util/json.h"

namespace engine {

// Directories and indexed checkpoints use the same path convention for text and image weights.
inline bool safetensors_path(const std::string &path) {
  return std::filesystem::is_directory(path) || path.ends_with(".safetensors.index.json") ||
         path.ends_with(".safetensors");
}

struct TensorHeader {
  std::string dtype;
  std::vector<uint64_t> shape;
  DiskSpan span;
};

struct Safetensors {
  std::vector<std::string> paths;  // DirectReader order
  std::unordered_map<std::string, TensorHeader> tensors;
};

struct SafetensorsSource {
  explicit SafetensorsSource(const std::filesystem::path &path);
  std::filesystem::path directory, member;
  Json params;

  // Rejects a nonmember shard, inconsistent index, gaps, overlaps and wrong tensor lengths.
  Safetensors read() const;
};

}  // namespace engine
