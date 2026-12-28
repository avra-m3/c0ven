// CPU-only check against the Nano snapshot in docs/model/nemochonk_inventory.md.
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api/model.h"
#include "load/direct.h"
#include "load/safetensors.h"
#include "models/nemochonk/model.h"
#include "models/nemochonk/residency.h"
#include "models/nemochonk/weights.h"
#include "quant.h"
#include "test_util.h"

namespace {

void check_factory_params(const std::filesystem::path &dir) {
  engine::SafetensorsSource source(dir);
  EXPECT(engine::nemochonk::matches_model(source), "factory refused snapshot");
  auto reject = [&](const char *key) {
    const bool matched = engine::nemochonk::matches_model(source);
    EXPECT(!matched, "factory accepted invalid %s", key);
    try {
      engine::nemochonk::open(source, {});
      EXPECT(false, "opened Nano with invalid %s", key);
    } catch (const std::runtime_error &e) {
      const std::string message = e.what();
      EXPECT(message.find("params.json") != std::string::npos && message.find(key) != std::string::npos,
             "invalid %s passed parameter checks: %s", key, e.what());
    }
  };
  auto alternative = source;
  alternative.params.object.at("hidden_dim").number = 8192;
  alternative.params.object.at("vocab_size").number = 131072;
  EXPECT(engine::nemochonk::matches_model(alternative), "rejected a smaller aligned head and FFN");
  alternative.params.object.at("vocab_size").number++;
  EXPECT(!engine::nemochonk::matches_model(alternative), "accepted an uneven vocabulary split");
  auto &pattern = source.params.object.at("hybrid_layer_pattern").string;
  std::swap(pattern[1], pattern[2]);
  reject("hybrid_layer_pattern");
  std::swap(pattern[1], pattern[2]);
  auto &topk = source.params.object.at("dsa").object.at("topk").number;
  const auto original = topk;
  topk = 1;
  reject("dsa.topk");
  std::printf("Nano factory rejected dsa.topk=%g\n", topk);
  topk = original;
  auto &length = source.params.object.at("max_position_embeddings");
  for (const char *bad : {"null", "false", "0", "1.5", "4294967296"}) {
    length = engine::parse_json(bad);
    reject("max_position_embeddings");
  }
  length = engine::parse_json("1048576");
  auto &flag = source.params.object.at("dsa").object.at("fp8_indexer");
  flag = engine::parse_json("1");
  reject("dsa.fp8_indexer");
  flag = engine::parse_json("true");
  auto &retention = source.params.object.at("residual").object.at("wide_residual").object.at("retention").object;
  for (const char *bad : {"null", "false", "\"0.1\"", "1e100"}) {
    retention.at("max_forget") = engine::parse_json(bad);
    reject("max_forget");
  }
  retention.erase("max_forget");
  reject("max_forget");
}

void splits(const engine::nemochonk::Weights &weights) {
  using namespace engine::nemochonk;
  auto check = [&](SplitTensor d, bool valid) {
    auto name = d.name;
    if (name.ends_with("_scale")) name.resize(name.size() - 6);
    try {
      check_split(d, weights.tensors.at(name));
      EXPECT(valid, "accepted invalid %s split: %lu %lu %lu", d.name.c_str(), d.rows, d.row_bytes, d.stride);
    } catch (const std::invalid_argument &) {
      EXPECT(!valid, "rejected valid %s split", d.name.c_str());
    }
  };
  check({"layers.5.gate.weight", 1, 3145728, 3145728}, true);
  check({"layers.5.gate.weight", 1, 1572864, 1572864}, false);
  check({"layers.5.attention.wk.weight", 1, 1572864, 1572864}, true);
  check({"layers.0.attention.wk.weight", 1, 28311552, 28311552}, true);
  check({"layers.0.attention.wk.weight", 1, 56623104, 56623104}, false);
  check({"tok_embeddings.weight", 262144, 3072, 6144}, true);
  check({"tok_embeddings.weight", 1, 805306368, 805306368}, false);
  check({"output.weight", 262144, 3072, 6144}, false);
  for (const std::string prefix : {"layers.5.", "mtp_layers.0."}) {
    const auto base = prefix + "experts.0.";
    check({base + "w1.weight", 1, 786432, 786432}, true);
    check({base + "w1.weight_scale", 1, 49152, 49152}, true);
    check({base + "w2.weight", 768, 1024, 2048}, true);
    check({base + "w2.weight_scale", 768, 64, 128}, true);
    check({base + "w1.weight", 4096, 192, 384}, false);
    check({base + "w1.weight_scale", 4096, 12, 24}, false);
    check({base + "w2.weight", 1, 786432, 786432}, false);
    check({base + "w2.weight_scale", 1, 49152, 49152}, false);
  }
}

bool rejected(const engine::SafetensorsSource &source, bool draft, const std::string &key) {
  try {
    engine::nemochonk::load_weights(source, draft);
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find(key) != std::string::npos) {
      std::printf("Nano rejected %s\n", e.what());
      return true;
    }
    std::fprintf(stderr, "expected error naming %s, got: %s\n", key.c_str(), e.what());
    return false;
  }
  std::fprintf(stderr, "accepted invalid %s\n", key.c_str());
  return false;
}

bool check_params(const std::filesystem::path &dir) {
  const engine::SafetensorsSource original(dir);
  bool ok = true;
  for (bool draft : {false, true}) {
    for (const std::string key : {"dsa.topk", "dsa.norm_eps", "nope"}) {
      auto source = original;
      auto &params = draft ? source.params.object.at("mtp") : source.params;
      if (key == "nope")
        params.object.at(key).string = "rope";
      else
        params.object.at("dsa").object.at(key.substr(4)).number *= 2;
      const auto path = (draft ? "mtp." : "") + key;
      ok &= rejected(source, draft, path);
      // Target recognition must ignore changes confined to the optional draft.
      if (engine::nemochonk::matches(source) != draft) {
        std::fprintf(stderr, "wrong target recognition for changed %s\n", path.c_str());
        ok = false;
      }
    }
  }
  return ok;
}

bool check_indexer_scale(const std::filesystem::path &dir, const std::vector<std::string> &paths) {
  namespace fs = std::filesystem;
  const std::string name = "layers.5.attention.indexer.wq_b.qscale_weight";
  // Transpose just the shape in a sparse copy of the pinned shard. Its byte ranges still agree with the index.
  std::ifstream shard(paths.front(), std::ios::binary);
  uint64_t length;
  EXPECT(shard.read(reinterpret_cast<char *>(&length), sizeof(length)), "cannot read header size");
  std::string header(length, '\0');
  EXPECT(shard.read(header.data(), length), "cannot read header");
  const auto pos = header.find(name);
  const auto shape = header.find("[512,96]", pos);
  EXPECT(shape != std::string::npos && shape < header.find('}', pos), "expected [512,96] for %s", name.c_str());
  header.replace(shape, 8, "[96,512]");

  char tmp[] = "/tmp/nano-scale-XXXXXX";
  EXPECT(::mkdtemp(tmp), "mkdtemp");
  const fs::path copy(tmp), file = copy / fs::path(paths.front()).filename();
  const auto index = "consolidated.safetensors.index.json";
  fs::create_symlink(fs::absolute(dir / index), copy / index);
  fs::create_symlink(fs::absolute(dir / "params.json"), copy / "params.json");
  for (size_t i = 1; i < paths.size(); ++i) fs::create_symlink(paths[i], copy / fs::path(paths[i]).filename());
  std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(&length), sizeof(length)) << header;
  fs::resize_file(file, fs::file_size(paths.front()));
  const bool ok = rejected(engine::SafetensorsSource(copy), false, name);
  fs::remove_all(copy);
  return ok;
}

void check_expert(const engine::nemochonk::Weights &weights, const std::filesystem::path &dir) {
  const auto &w1 = weights.tensors.at("layers.5.experts.0.w1.weight");
  const auto &w2 = weights.tensors.at("layers.5.experts.0.w2.weight");
  EXPECT(w1.type == QT_MXFP4 && w2.type == QT_MXFP4, "wrong expert type");
  EXPECT(w1.shape == std::vector<uint64_t>({4096, 768}) && w2.shape == std::vector<uint64_t>({768, 4096}),
         "wrong logical expert shapes");
  const std::array parts{w1.data, w1.scale.value(), w2.data, w2.scale.value()};
  uint64_t budget = 0;
  for (auto p : parts) budget += engine::DirectReader::span(p.offset, p.bytes);
  engine::DirectReader reader(weights.paths);
  engine::DiskBacking backing(reader, 1, budget);
  const auto lease = backing.acquire(parts);

  // Independent absolute offsets from the pinned shard header, including the 8-byte prefix.
  const off_t offsets[] = {14844720882, 14846293746, 14846392050, 14847964914};
  const int fd = ::open((dir / "consolidated-00002-of-00004.safetensors").c_str(), O_RDONLY | O_CLOEXEC);
  EXPECT(fd >= 0, "cannot open expert shard");
  for (size_t i = 0; i < parts.size(); ++i) {
    std::vector<uint8_t> expected(i % 2 ? 98304 : 1572864);
    EXPECT(::pread(fd, expected.data(), expected.size(), offsets[i]) == ssize_t(expected.size()), "pread part %zu", i);
    const auto actual = lease.part(i);
    EXPECT(actual.size() == expected.size() && !std::memcmp(actual.data(), expected.data(), expected.size()),
           "expert part %zu differs from pread", i);
  }
  ::close(fd);
}

}  // namespace

int main() {
  const char *path = std::getenv("FLASH_NANO_DIR");
  if (!path || !*path) return test::skip("set FLASH_NANO_DIR to the Nano snapshot");
  const std::filesystem::path dir(path);
  check_factory_params(dir);
  const auto weights = engine::nemochonk::load_weights(path);
  EXPECT(weights.paths.size() == 4, "wrong shard count");
  std::array<uint64_t, 257> counts{}, bytes{};
  for (const auto &[name, w] : weights.tensors) {
    EXPECT(w.type == QT_MXFP4 || w.type == QT_BF16 || w.type == QT_F32, "%s: unexpected type", name.c_str());
    EXPECT(w.scale.has_value() == (w.type == QT_MXFP4), "%s: wrong scale pairing", name.c_str());
    if (name.ends_with(".attention.indexer.wq_b.weight"))
      EXPECT(!w.qscale, "%s: indexer must retain original BF16 values", name.c_str());
    ++counts[w.type];
    bytes[w.type] += w.data.bytes + (w.scale ? w.scale->bytes : 0);
  }
  EXPECT(counts[QT_MXFP4] == 28672 && bytes[QT_MXFP4] == 47915728896, "wrong packed inventory");
  EXPECT(counts[QT_BF16] == 1028 && bytes[QT_BF16] == 9996222910, "wrong BF16 inventory");
  EXPECT(counts[QT_F32] == 28 && bytes[QT_F32] == 57344, "wrong router inventory");
  check_expert(weights, dir);
  const auto draft = engine::nemochonk::load_weights(path, true);
  splits(draft);
  uint64_t physical = 0, payload = 0;
  for (const auto &[name, w] : draft.tensors) {
    if (!name.starts_with("mtp_")) continue;
    ++physical;
    payload += w.data.bytes;
    for (const auto &s : {w.scale, w.qscale}) {
      if (!s) continue;
      ++physical;
      payload += s->bytes;
    }
  }
  // The indexer scale is checked on input and discarded.
  EXPECT(physical + 1 == 2081 && payload + 512 * 96 * 4 == 1878470656, "wrong draft inventory");
  EXPECT(draft.tensors.size() == weights.tensors.size() + 1049, "unexpected draft weight count");
  for (const auto &input : {(dir / "consolidated.safetensors.index.json").string(), weights.paths.back()}) {
    try {
      engine::open_model(input, {});
      EXPECT(false, "unexpected engine for %s", input.c_str());
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()) == "Nano requires a measured routing profile", "%s", e.what());
    }
  }
  std::puts("Nano: text inventory, packed expert pread and factory profile requirement passed");
  bool ok = check_params(dir);
  ok &= check_indexer_scale(dir, weights.paths);
  EXPECT(ok, "invalid Nano checkpoint checks failed");
  std::puts("Nano: target and draft attention parameters and target indexer scale checked");
}
