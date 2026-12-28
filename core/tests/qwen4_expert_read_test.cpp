// Expert batch errors, bounded cold leases and staging from the checkpoint layout.
#include <unistd.h>

#include "models/shared/qwen-family/expert_batch.h"
#include "models/shared/qwen-family/expert_load.h"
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
  qwen_family::HostLayer layer;
  layer.shape.n_embd = 4;
  layer.gate_bytes = 8;
  layer.down_bytes = 16;
  layer.down_parts = 2;
  layer.stg_up_off = 4;
  layer.stg_down_off = 8;
  layer.slot_of = {0, -1, -1};
  layer.weights.resize(3);
  layer.arena.resize(3);
  layer.matrices = {{{0, 1, 8}, {0, 33, 8}, {0, 67, 16}}};
  qwen_family::ExpertLeases leases{&store, {}};
  const auto w = leases.get(layer, 1);
  EXPECT(leases.get(layer, 1).gate == w.gate, "repeated row borrowed a second slot");
  EXPECT(w.gate[0] == 9 && w.up[0] == 41 && w.down[0] == 83, "wrong span offset");
  auto incoming = store.promote(layer.spans(2));
  EXPECT(incoming.part(2)[0] == 99, "promotion incorrectly shared a decode lease");
  std::array<uint8_t, 16> stage;
  layer.stage(stage.data(), 1, w);
  const std::array<uint8_t, 16> expected{13, 14, 15, 16, 45, 46, 47, 48, 85, 86, 89, 90, 93, 94, 97, 98};
  EXPECT(stage == expected, "rank one did not gather the second half of each down row");
  leases.held.clear();
  EXPECT(leases.get(layer, 2).down[0] == 99, "the next layer could not reuse the ring");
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
