// Nano text weights on disk. No device context or payload allocation.
#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "load/backing.h"

namespace engine {

struct SafetensorsSource;
struct Json;

namespace nemochonk {

inline constexpr uint32_t routed_layers = 28;

enum class Transform { direct, updates, read, write, retention, decay };

enum class SplitAxis { whole, rows, columns };

struct Weight {
  uint32_t type;  // QT_*
  std::vector<uint64_t> shape;  // logical, outermost first
  DiskSpan data;  // stored bytes
  std::optional<DiskSpan> scale;  // separate E8M0 bytes for MXFP4
  std::optional<DiskSpan> qscale;  // F32 per 32 BF16 weights, used only at load
  SplitAxis split = SplitAxis::whole;  // physical planes share the logical weight's axis
  uint32_t storage = UINT32_MAX;  // GGML type for GGUF; otherwise use data and separate scales
  Transform transform = Transform::direct;
  uint64_t plane_bytes(bool scales = false) const;  // after conversion
};

inline constexpr uint32_t max_context = 1u << 20;

struct ModelShape {
  uint32_t max_position_embeddings = max_context;
  uint32_t hidden_dim = 12288, vocab_size = 262144;
  std::string pattern;
  bool fp8_indexer = false, fp8_kv_cache = false;
  bool mtp_fp8_indexer = false, mtp_fp8_kv_cache = false;
};

struct Weights {
  std::vector<std::string> paths;  // DirectReader order
  std::unordered_map<std::string, Weight> tensors;  // original names, scales attached to weights
  bool gguf = false;
  ModelShape shape;
};

Json target_params();
Weights load_gguf(const std::string &path, const std::string &draft);
bool matches(const SafetensorsSource &source);
Weights load_weights(const SafetensorsSource &source, bool draft = false);
Weights load_weights(const std::string &path, bool draft = false);

}  // namespace nemochonk
}  // namespace engine
