// Expert batch errors, bounded cold leases and staging from the checkpoint layout.
#include <unistd.h>

#include "models/shared/qwen-family/expert_batch.h"
#include "models/shared/qwen-family/expert_load.h"
#include "quant.h"
#include "test_util.h"

namespace {

void cold_experts() {
  using namespace engine;
  char path[] = "qwen4_cold_expert.XXXXXX";
  const int fd = mkstemp(path);
  EXPECT(fd >= 0, "creating expert shard");
  std::array<uint8_t, 4096> data;
  for (size_t i = 0; i < data.size(); ++i) data[i] = i;
  EXPECT(write(fd, data.data(), data.size()) == ssize_t(data.size()), "writing expert shard");
  close(fd);
  shared::ExpertResidency store({path}, 1, 1, 3 * 4096, nullptr, 1);
  unlink(path);
  const shared::ExpertBank bank{5, 2, 3, 1, 4, 2, 4};
  const GgufTensor gate{"gate", QT_F16, {4, 2, 3}, 0, 1, 48}, up{"up", QT_F16, {4, 2, 3}, 0, 65, 48};
  GgufTensor down{"down", QT_F32, {2, 4, 3}, 0, 129, 96};
  qwen_family::HostLayer layer(bank, gate, up, down);
  const auto single = layer.cache_layout(1);
  const auto pair = layer.cache_layout(2);
  EXPECT(single.slot_bytes == 768 && pair.slot_bytes == 768 && pair.up_off == 256 && pair.down_off == 512,
         "padded cache layout");
  qwen_family::place_experts(layer, {1, 0, 0}, {}, [](uint64_t) -> uint8_t * {
    throw std::runtime_error("unexpected arena allocation");
  });
  --down.bytes;
  try {
    qwen_family::HostLayer bad(bank, gate, up, down);
    EXPECT(false, "bound an incomplete matrix");
  } catch (const std::invalid_argument &) {
  }
  qwen_family::ExpertLeases leases{&store, {}};
  const auto w = leases.get(layer, 1);
  EXPECT(leases.get(layer, 1).gate == w.gate, "repeated row borrowed a second slot");
  EXPECT(w.gate[0] == 17 && w.up[0] == 81 && w.down[0] == 161, "wrong span offset");
  auto incoming = store.promote(layer.spans(2));
  EXPECT(incoming.part(2)[0] == 193, "promotion incorrectly shared a decode lease");
  std::vector<uint8_t> stage(pair.slot_bytes);
  for (uint32_t rank = 0; rank < 2; ++rank) {
    layer.stage(stage.data(), rank, w);
    for (uint32_t i = 0; i < 8; ++i) {
      EXPECT(stage[i] == 17 + 8 * rank + i && stage[pair.up_off + i] == 81 + 8 * rank + i, "gate and up slices");
    }
    for (uint32_t i = 0; i < 16; ++i)
      EXPECT(stage[pair.down_off + i] == 161 + 8 * (i / 4) + 4 * rank + i % 4, "down row slice");
  }
  leases.held.clear();
  EXPECT(leases.get(layer, 2).down[0] == 193, "the next layer could not reuse the ring");
}

}  // namespace

int main() {
  char path[] = "qwen4_expert_read.XXXXXX";
  const int fd = mkstemp(path);
  EXPECT(fd >= 0, "creating the empty shard failed");
  close(fd);
  try {
    engine::DirectReader reader({path}, 4);
    unlink(path);
    engine::GgufTensor tensor{};
    const std::vector<uint32_t> experts(64, 0);
    engine::qwen_family::ExpertBatch batch;
    const uint64_t stride = 3 * batch.capacity(1);
    batch.buf = engine::aligned_buffer(experts.size() * stride);
    try {
      batch.read(reader, experts, {&tensor, &tensor, &tensor}, 1, 1, stride);
      EXPECT(false, "the empty shard supplied an expert");
    } catch (const std::runtime_error &error) {
      EXPECT(std::string(error.what()) == std::string(path) + " is shorter than its tensor table says",
             "unexpected read error: %s", error.what());
    }
    cold_experts();
  } catch (const std::runtime_error &error) {
    unlink(path);
    if (std::string(error.what()).find("with O_DIRECT") != std::string::npos) return test::skip(error.what());
    throw;
  }
  return 0;
}
