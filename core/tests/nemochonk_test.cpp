// CPU-only check against the Nano snapshot in docs/model/nemochonk_inventory.md.
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/model.h"
#include "load/direct.h"
#include "load/safetensors.h"
#include "models/nemochonk/model.h"
#include "models/nemochonk/weights.h"
#include "quant.h"
#include "test_util.h"

namespace {

void check_params(const std::filesystem::path &dir) {
  engine::SafetensorsSource source(dir);
  EXPECT(engine::nemochonk::matches_model(source), "factory refused snapshot");
  auto &retention = source.params.object.at("residual").object.at("wide_residual").object.at("retention").object;
  auto reject = [&] {
    EXPECT(!engine::nemochonk::matches_model(source), "factory accepted invalid max_forget");
    try {
      engine::nemochonk::open(source, {});
      EXPECT(false, "opened Nano with invalid max_forget");
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()).find("params.json") != std::string::npos,
             "invalid max_forget passed parameter checks: %s", e.what());
    }
  };
  for (const char *bad : {"null", "false", "\"0.1\"", "1e100"}) {
    retention.at("max_forget") = engine::parse_json(bad);
    reject();
  }
  retention.erase("max_forget");
  reject();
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
  check_params(dir);
  const auto weights = engine::nemochonk::load_weights(path);
  EXPECT(weights.paths.size() == 4, "wrong shard count");
  std::array<uint64_t, 257> counts{}, bytes{};
  for (const auto &[name, w] : weights.tensors) {
    EXPECT(w.type == QT_MXFP4 || w.type == QT_BF16 || w.type == QT_F32, "%s: unexpected type", name.c_str());
    EXPECT(w.scale.has_value() == (w.type == QT_MXFP4), "%s: wrong scale pairing", name.c_str());
    ++counts[w.type];
    bytes[w.type] += w.data.bytes + (w.scale ? w.scale->bytes : 0);
  }
  EXPECT(counts[QT_MXFP4] == 28672 && bytes[QT_MXFP4] == 47915728896, "wrong packed inventory");
  EXPECT(counts[QT_BF16] == 1028 && bytes[QT_BF16] == 9996222910, "wrong BF16 inventory");
  EXPECT(counts[QT_F32] == 28 && bytes[QT_F32] == 57344, "wrong router inventory");
  check_expert(weights, dir);
  const auto draft = engine::nemochonk::load_weights(path, true);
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
}
