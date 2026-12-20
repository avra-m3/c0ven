// Indexed safetensors. Only the index and shard headers are read.
#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "load/backing.h"

namespace engine {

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
  nlohmann::json params;

  // Rejects a nonmember shard, inconsistent index, gaps, overlaps and wrong tensor lengths.
  Safetensors read() const;
};

}  // namespace engine
