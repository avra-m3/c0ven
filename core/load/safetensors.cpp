#include "load/safetensors.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

namespace engine {
namespace {

namespace fs = std::filesystem;
constexpr auto kIndex = "consolidated.safetensors.index.json";
constexpr uint64_t kMaxHeader = 100'000'000;

Json parse(std::ifstream &file, uint64_t bytes, const fs::path &path, bool shard = false) {
  if (!bytes || bytes > kMaxHeader) throw std::runtime_error(path.string() + ": invalid JSON length");
  std::string data(bytes, '\0');
  if (!file.read(data.data(), bytes)) throw std::runtime_error(path.string() + ": short read");
  Json root = parse_json(data, /*reject_duplicates=*/true);
  if (root.kind != Json::Kind::Object) throw std::runtime_error(path.string() + ": expected JSON object");
  if (shard) {
    for (const auto &[name, entry] : root.object) {
      if (entry.kind != Json::Kind::Object) throw std::runtime_error(path.string() + ": invalid tensor entry");
    }
  }
  return root;
}

Json document(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  return parse(file, fs::file_size(path), path);
}

uint64_t number(const Json &value) {
  if (value.kind != Json::Kind::Number || !std::isfinite(value.number) || value.number < 0 ||
      value.number > 9007199254740992.0 || std::floor(value.number) != value.number)
    throw std::runtime_error("safetensors: expected unsigned integer");
  return static_cast<uint64_t>(value.number);
}

const std::string &text(const Json &value, const char *what) {
  if (value.kind != Json::Kind::String) throw std::runtime_error(std::string("safetensors: expected string for ") + what);
  return value.string;
}

TensorHeader tensor(const std::string &name, const Json &entry, uint32_t shard, uint64_t base, uint64_t size) {
  const auto &offsets = entry.at("data_offsets");
  const auto &shape = entry.at("shape");
  if (offsets.kind != Json::Kind::Array || offsets.array.size() != 2 || shape.kind != Json::Kind::Array)
    throw std::runtime_error(name + ": invalid shape or offsets");
  const auto start = number(offsets.array[0]), end = number(offsets.array[1]);
  if (end <= start || end > size - base) throw std::runtime_error(name + ": invalid extent");
  TensorHeader t{text(entry.at("dtype"), "dtype"), {}, {shard, base + start, end - start}};
  uint64_t bytes = t.dtype == "U8" ? 1 : t.dtype == "BF16" ? 2 : t.dtype == "F32" ? 4 : 0;
  if (!bytes) throw std::runtime_error(name + ": unsupported dtype " + t.dtype);
  for (const auto &dim : shape.array) {
    const auto n = number(dim);
    if (!n || n > t.span.bytes / bytes) throw std::runtime_error(name + ": invalid dimension");
    bytes *= n;
    t.shape.push_back(n);
  }
  if (bytes != t.span.bytes) throw std::runtime_error(name + ": wrong byte length");
  return t;
}

}  // namespace

SafetensorsSource::SafetensorsSource(const fs::path &path) {
  directory = fs::absolute(path);
  if (!fs::is_directory(directory)) {
    if (directory.filename() != kIndex) member = directory.filename();
    directory = directory.parent_path();
  }
  params = document(directory / "params.json");
}

Safetensors SafetensorsSource::read() const {
  const auto index = document(directory / kIndex);
  const auto &mapping = index.at("weight_map");
  if (mapping.kind != Json::Kind::Object || mapping.object.empty())
    throw std::runtime_error("invalid safetensors weight_map");
  std::set<std::string> shards;
  for (const auto &[_, value] : mapping.object) {
    const auto &name = text(value, "weight_map");
    if (name.find('\0') != std::string::npos || fs::path(name).filename() != name || !name.ends_with(".safetensors"))
      throw std::runtime_error("invalid shard name: " + name);
    shards.insert(name);
  }
  if (!member.empty() && !shards.contains(member.string()))
    throw std::runtime_error(member.string() + ": not in safetensors index");

  Safetensors result;
  uint64_t remaining = number(index.at("metadata").at("total_size"));
  for (const auto &name : shards) {
    const auto path = directory / name;
    const uint64_t size = fs::file_size(path);
    std::ifstream file(path, std::ios::binary);
    static_assert(std::endian::native == std::endian::little);
    uint64_t length;
    if (!file.read(reinterpret_cast<char *>(&length), 8) || size < 8 || length > size - 8)
      throw std::runtime_error(name + ": invalid safetensors header");
    const auto header = parse(file, length, path, true);
    const uint64_t base = length + 8;
    if (size - base > remaining) throw std::runtime_error(name + ": invalid payload");
    remaining -= size - base;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const auto &[key, entry] : header.object) {
      if (key == "__metadata__") continue;
      const auto *mapped = mapping.find(key);
      if (!mapped || mapped->kind != Json::Kind::String || mapped->string != name)
        throw std::runtime_error(key + ": misindexed tensor");
      auto t = tensor(key, entry, uint32_t(result.paths.size()), base, size);
      spans.emplace_back(t.span.offset, t.span.bytes);
      result.tensors.emplace(key, std::move(t));
    }
    std::sort(spans.begin(), spans.end());
    uint64_t cursor = base;
    for (auto [offset, bytes] : spans) {
      if (offset != cursor) throw std::runtime_error(name + ": gap or overlap");
      cursor += bytes;
    }
    if (cursor != size) throw std::runtime_error(name + ": trailing bytes");
    result.paths.push_back(path.string());
  }
  if (remaining || result.tensors.size() != mapping.object.size())
    throw std::runtime_error("incomplete safetensors index");
  return result;
}

}  // namespace engine
