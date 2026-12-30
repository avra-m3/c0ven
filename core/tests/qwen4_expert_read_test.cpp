// Expert batch errors, bounded cold leases and staging from the checkpoint layout.
#include <unistd.h>

#include <cstring>

#include "models/shared/expert_movement.h"

#include "models/shared/qwen-family/expert_batch.h"
#include "models/shared/qwen-family/expert_load.h"
#include "quant.h"
#include "test_util.h"

namespace {

void staging() {
  using namespace engine;
  const shared::ExpertBank bank{5, 2, 3, 1, 4, 2, 4};
  const GgufTensor gate{"gate", QT_F16, {4, 2, 3}, 0, 1, 48}, up{"up", QT_F16, {4, 2, 3}, 0, 65, 48};
  const GgufTensor down{"down", QT_F32, {2, 4, 3}, 0, 129, 96};
  {
    // The cached IDs are sorted, but the profile gives the larger ID priority. Count magnitudes
    // need not fit in the float table that carries the static rank from one placement to the next.
    constexpr uint64_t big = 1ull << 60;
    std::array<uint64_t, 3> profile{0, big, big + 1};
    std::array<float, 3> rank{};
    auto disk = [](uint64_t) -> uint8_t * { throw std::runtime_error("unexpected host piece"); };
    for (uint32_t cached : {2, 1, 3, 2}) {
      qwen_family::HostLayer layer(bank, gate, up, down);
      layer.cache_layout(1);
      qwen_family::place_experts(layer, {cached, 0, 0}, profile, disk, rank);
      EXPECT(rank[2] > rank[1] && rank[1] > rank[0], "cold priority lost");
      EXPECT(layer.slot_of[2] == int32_t(cached - 1) && (layer.slot_of[0] >= 0) == (cached == 3),
             "wrong resident set after a change in capacity");
      profile = {uint64_t(rank[0]), uint64_t(rank[1]), uint64_t(rank[2])};
    }
  }
  for (bool cold : {false, true}) {
    qwen_family::HostLayer layer(bank, gate, up, down);
    layer.cache_layout(1);
    uint8_t arena[3][64]{{1}, {2}, {3}};
    unsigned next = 0;
    qwen_family::place_experts(layer, {0, 3, 3}, {}, [&](uint64_t bytes) {
      EXPECT(bytes == 64 && next < 3, "piece size");
      return arena[next++];
    });
    std::vector<qwen_family::HostLayer::PieceMove> copies;
    auto prepare = [&] {
      layer.prepare();
      layer.refill(1, 0, cold, copies);
      layer.refill(0, 1, cold, copies);
    };
    auto old = [&] {
      EXPECT(layer.uncached.size() == 3 && layer.stage_of[2] == 2 && layer.slot_of[1] == -1 &&
                 layer.weights[2].gate == arena[2], "published before both uploads");
    };
    shared::ExpertMovement failed;
    try {
      failed.publish(2, prepare, [&](size_t c) {
        old();
        if (c) throw std::runtime_error("rank 1");
      }, [&] { layer.publish(); });
      EXPECT(false, "ignored upload failure");
    } catch (const std::runtime_error &) {
    }
    old();
    copies.clear();
    shared::ExpertMovement movement;
    movement.publish(2, prepare, [&](size_t) { old(); }, [&] { layer.publish(); });
    EXPECT(copies.size() == (cold ? 0 : 2), "wrong staging copies");
    for (auto it = copies.rbegin(); it != copies.rend(); ++it) std::memcpy(it->to, it->from, it->bytes);
    EXPECT(layer.uncached.size() == 1 && layer.uncached.front() == 2 && layer.stage_of[2] == 0 &&
               layer.slot_of[0] == 1 && layer.slot_of[1] == 0 && layer.weights[2].gate == layer.pieces[0] &&
               layer.weights[2].gate[0] == 3, "parallel compaction lost the last expert");
  }
}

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
  qwen_family::ExpertJobs misses(&store);
  const auto &first = misses.gather(layer, [](auto append) {
    append(1, 0, 1);
    append(1, 1, 1);
  });
  const auto w = first[0].expert;
  EXPECT(first[1].expert.gate == w.gate, "repeated row borrowed a second slot");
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
  try {
    store.backing().acquire(layer.spans(2));
    EXPECT(false, "returned the first slot before retirement");
  } catch (const std::runtime_error &) {
  }
  const auto spans = layer.matrices;
  layer.weights[1] = layer.view(data.data());
  const auto &jobs = misses.gather(layer, [](auto append) {
    append(2, 0, 0.25f);
    append(1, 0, 0.75f);
    append(2, 1, 1);
  });
  EXPECT(jobs.size() == 3 && jobs[0].w == 0.25f && jobs[1].w == 0.75f && jobs[2].tok == 1, "reordered CPU jobs");
  EXPECT(jobs[1].expert == layer.weights[1] && jobs[0].expert == jobs[2].expert &&
             jobs[2].expert.row_major_down && jobs[2].expert.down[0] == 193, "changed a job's planes");
  const auto single_miss = [](auto append) { append(2, 0, 1); };
  auto other = layer;
  other.matrices[1].offset = data.size();
  try {
    misses.gather(other, single_miss);
    EXPECT(false, "reused a lease across layers");
  } catch (const std::runtime_error &) {
  }
  other.matrices = spans;
  other.matrices[2].offset += 8;
  const auto &next = misses.gather(other, single_miss);
  EXPECT(next.size() == 1 && next[0].expert.down[0] == 201, "a failed bank leaked jobs or slots");
  EXPECT(misses.gather(layer, [](auto) {}).empty(), "empty bank retained jobs");

  auto reads = [&] { return shared::MissLeases(&store.backing(), store.backing().stream_slots(1)); };
  const uint32_t count[] = {0, 2, 1};
  uint8_t done[] = {0, 0, 0};
  auto emit = [&](uint32_t e, const auto &expert) {
    EXPECT(!done[e] && expert.down[0] == (e == 1 ? 32 : 193), "bad staged rank slice");
    done[e] = 1;
  };
  try {
    layer.stage_routed(count, done, 0, reads(), [](uint32_t e, const auto &) {
      EXPECT(e == 1, "did not stage the host expert while reading");
      throw std::runtime_error("staging error");
    });
    EXPECT(false, "lost staging error");
  } catch (const std::runtime_error &) {
  }
  layer.stage_routed(count, done, 1, reads(), emit);
  EXPECT(done[1] && !done[2], "staged a rare expert");
  layer.stage_routed(count, done, 0, reads(), emit);
  EXPECT(done[2], "missed a routed disk expert");

  // The same expert arrives row-major in a disk batch and rank-major from the arena.
  for (uint32_t cut : {1u, 3u}) {
    qwen_family::HostLayer skew({5, 2, 3, 1, 4, 4, 4},
                                {"gate", QT_F16, {4, 4, 3}, 0, 257, 96},
                                {"up", QT_F16, {4, 4, 3}, 0, 385, 96},
                                {"down", QT_F32, {4, 4, 3}, 0, 513, 192});
    skew.cache_layout(2, cut);
    qwen_family::place_experts(skew, {0, 0, 0}, {}, [](uint64_t) -> uint8_t * {
      throw std::runtime_error("unexpected arena allocation");
    });
    const auto &cold = misses.gather(skew, single_miss).at(0).expert;
    skew.product.validate(cold);
    EXPECT(cold.row_major_down && cold.down_parts == 1, "cold job interpreted as a pair of equal ranks");
    std::array<uint8_t, 128> packed;
    std::memcpy(packed.data(), cold.gate, 32);
    std::memcpy(packed.data() + 32, cold.up, 32);
    skew.store_down(packed.data() + 64, cold.down);
    // The path was unlinked above. Swap workers must keep reading the original handles.
    DirectReader reader({path}, 4, store.reader().handles());
    DiskBacking ring(reader, reader.pool().size(), skew.read_slot_bytes());
    std::array<std::array<uint8_t, 128>, 12> pieces{};
    reader.pool().run(pieces.size(), [&](size_t i) {
      skew.store_piece(pieces[i].data(), ring.acquire(skew.spans(2)));
    });
    for (const auto &piece : pieces) EXPECT(piece == packed, "direct demotion changed the arena bytes");
    const auto hot = skew.view(packed.data());
    skew.product.validate(hot);
    for (unsigned r = 0; r < 2; ++r) {
      const auto &s = skew.slices[r];
      std::vector<uint8_t> a(s.layout.slot_bytes), b(s.layout.slot_bytes);
      skew.stage(a.data(), r, cold);
      skew.stage(b.data(), r, hot);
      EXPECT(a == b, "unequal staging depends on expert tier");
      for (unsigned row = 0; row < 4; ++row)
        EXPECT(std::memcmp(a.data() + s.layout.down_off + row * s.rows * 4,
                           data.data() + 513 + 2 * 64 + row * 16 + s.first * 4, s.rows * 4) == 0,
               "wrong columns in unequal cold batch");
    }
  }
}

}  // namespace

int main() {
  staging();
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
