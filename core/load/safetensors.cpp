#include "load/safetensors.h"

#include <algorithm>
#include <bit>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace engine {
namespace {

using nlohmann::json;
namespace fs = std::filesystem;
constexpr auto kIndex = "consolidated.safetensors.index.json";
constexpr uint64_t kMaxHeader = 100'000'000;

json parse(std::ifstream &file, uint64_t bytes, const fs::path &path, bool shard = false) {
  if (!bytes || bytes > kMaxHeader) throw std::runtime_error(path.string() + ": invalid JSON length");
  std::string data(bytes, '\0');
  if (!file.read(data.data(), bytes)) throw std::runtime_error(path.string() + ": short read");
  // The default DOM parser silently replaces duplicate tensor names.
  std::vector<std::unordered_set<std::string>> keys;
  json header = json::object();
  std::string name;
  auto root = json::parse(data, [&](int depth, json::parse_event_t event, json &value) {
    if (event == json::parse_event_t::object_start) keys.emplace_back();
    if (event == json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
      throw std::runtime_error(path.string() + ": duplicate JSON key " + value.dump());
    if (event == json::parse_event_t::object_end) keys.pop_back();
    // The callback parser scans the parent for discarded entries at every object end.
    // Move each shard entry out immediately so that scan stays constant time.
    if (shard && depth == 1) {
      if (event == json::parse_event_t::key) name = value.get<std::string>();
      if (event == json::parse_event_t::object_end) {
        header.emplace(name, std::move(value));
        return false;
      }
      if (event == json::parse_event_t::value || event == json::parse_event_t::array_start)
        throw std::runtime_error(path.string() + ": invalid tensor entry");
    }
    return true;
  });
  if (!root.is_object()) throw std::runtime_error(path.string() + ": expected JSON object");
  return shard ? std::move(header) : std::move(root);
}

json document(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  return parse(file, fs::file_size(path), path);
}

uint64_t number(const json &value) {
  if (!value.is_number_unsigned()) throw std::runtime_error("safetensors: expected unsigned integer");
  return value.get<uint64_t>();
}

TensorHeader tensor(const std::string &name, const json &entry, uint32_t shard, uint64_t base, uint64_t size) {
  const auto &offsets = entry.at("data_offsets");
  const auto &shape = entry.at("shape");
  if (!offsets.is_array() || offsets.size() != 2 || !shape.is_array())
    throw std::runtime_error(name + ": invalid shape or offsets");
  const auto start = number(offsets[0]), end = number(offsets[1]);
  if (end <= start || end > size - base) throw std::runtime_error(name + ": invalid extent");
  TensorHeader t{entry.at("dtype").get<std::string>(), {}, {shard, base + start, end - start}};
  uint64_t bytes = t.dtype == "U8" ? 1 : t.dtype == "BF16" ? 2 : t.dtype == "F32" ? 4 : 0;
  if (!bytes) throw std::runtime_error(name + ": unsupported dtype " + t.dtype);
  for (const auto &dim : shape) {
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
  if (!mapping.is_object() || mapping.empty()) throw std::runtime_error("invalid safetensors weight_map");
  std::set<std::string> shards;
  for (const auto &value : mapping) {
    const auto &name = value.get_ref<const std::string &>();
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
    if (!header.is_object() || size - base > remaining) throw std::runtime_error(name + ": invalid payload");
    remaining -= size - base;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const auto &[key, entry] : header.items()) {
      if (key == "__metadata__") continue;
      if (!mapping.contains(key) || mapping.at(key) != name) throw std::runtime_error(key + ": misindexed tensor");
      auto t = tensor(key, entry, result.paths.size(), base, size);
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
  if (remaining || result.tensors.size() != mapping.size()) throw std::runtime_error("incomplete safetensors index");
  return result;
}

}  // namespace engine
