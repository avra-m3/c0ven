// Nano text weights on disk. No device context or payload allocation.
#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "load/backing.h"

namespace engine {

struct SafetensorsSource;

namespace nemochonk {

enum class SplitAxis { whole, rows, columns };

struct Weight {
  uint32_t type;  // QT_*
  std::vector<uint64_t> shape;  // logical, outermost first
  DiskSpan data;
  std::optional<DiskSpan> scale;  // separate E8M0 bytes for MXFP4
  std::optional<DiskSpan> qscale;  // F32 per 32 BF16 weights, used only at load
  SplitAxis split = SplitAxis::whole;  // physical planes share the logical weight's axis
};

struct Weights {
  std::vector<std::string> paths;  // DirectReader order
  std::unordered_map<std::string, Weight> tensors;  // original names, scales attached to weights
};

bool matches(const SafetensorsSource &source);
Weights load_weights(const SafetensorsSource &source, bool draft = false);
Weights load_weights(const std::string &path, bool draft = false);

}  // namespace nemochonk
}  // namespace engine
