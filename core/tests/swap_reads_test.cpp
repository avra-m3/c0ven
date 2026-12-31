// Displaced experts from two shards. Decode reads take priority without stopping pack jobs.
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <stdexcept>

#include "models/shared/qwen-family/expert_load.h"
#include "models/shared/swap_reads.h"
#include "quant.h"
#include "test_util.h"

using namespace engine;
using shared::SwapReads;
using Mode = SwapReads::Mode;

int main() {
  namespace fs = std::filesystem;
  using namespace std::chrono_literals;
  std::string dir = (fs::current_path() / "swap_reads.XXXXXX").string();
  EXPECT(::mkdtemp(dir.data()), "cannot create test directory");
  const std::string a = dir + "/a", b = dir + "/b";
  constexpr size_t bytes = 4096;
  const GgufTensor gate{"gate", QT_F16, {32, 64, 3}, 0, 32, 3 * bytes};
  const GgufTensor up{"up", QT_F16, {32, 64, 3}, 0, 64 + gate.bytes, 3 * bytes};
  const GgufTensor down{"down", QT_F16, {64, 32, 3}, 1, 96, 3 * bytes};
  std::mt19937 rng(123);
  auto shard = [&](const std::string &path, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto &x : v) x = (uint8_t)rng();
    EXPECT(std::ofstream(path, std::ios::binary).write((const char *)v.data(), n), "cannot write shard");
    return v;
  };
  const auto gu = shard(a, up.offset + up.bytes), d = shard(b, down.offset + down.bytes);
  qwen_family::HostLayer layer({5, 2, 3, 1, 32, 64, 32}, gate, up, down);
  layer.cache_layout(2, 16);
  layer.slot_of = {0, 1, 2};
  DirectReader reader({a, b}, SwapReads::workers);
  DiskBacking staging(reader, SwapReads::workers, layer.read_slot_bytes());
  ReadPriority priority;
  SwapReads batch{reader.pool(), staging, priority};
  std::vector<uint8_t> pieces(9 * bytes);
  auto spans = [&](size_t i) { return layer.spans(2 - i); };
  auto store = [&](size_t i, const DiskBacking::Lease &lease) {
    auto *piece = pieces.data() + i * 3 * bytes;
    layer.store_piece(piece, lease);
    for (uint32_t r = 0; r < layer.down_parts; ++r) {
      std::vector<uint8_t> file(layer.slices[r].layout.slot_bytes), arena(file.size());
      layer.pack_cache(file.data(), r, layer.view(lease));
      layer.pack_cache(arena.data(), r, layer.view(piece));
      EXPECT(file == arena, "different rank %u cache runs from disk and arena", r);
    }
  };
  auto check = [&] {
    for (size_t i = 0; i < 3; ++i) {
      const size_t off = (2 - i) * bytes;
      const auto *piece = pieces.data() + i * 3 * bytes;
      EXPECT(!std::memcmp(piece, gu.data() + gate.offset + off, bytes), "gate");
      EXPECT(!std::memcmp(piece + bytes, gu.data() + up.offset + off, bytes), "up");
      for (uint32_t r = 0; r < layer.down_parts; ++r) {
        const auto &s = layer.slices[r];
        for (size_t row = 0; row < 32; ++row)
          EXPECT(!std::memcmp(piece + 2 * bytes + s.down0 + row * s.rows * 2,
                              d.data() + down.offset + off + row * 128 + s.first * 2, s.rows * 2), "down");
      }
    }
  };

  std::future<void> round;
  std::promise<void> packed;
  auto ready = packed.get_future();
  try {
    priority.foreground([&] {
      round = std::async(std::launch::async, [&] {
        batch.run(Mode::background, 3, spans, store, 1, [&](size_t) { packed.set_value(); });
      });
      EXPECT(ready.wait_for(5s) == std::future_status::ready, "decode blocked packing");
      EXPECT(round.wait_for(20ms) == std::future_status::timeout && !reader.bytes_read(), "reads passed decode");
      throw std::runtime_error("decode failed");
    });
  } catch (const std::runtime_error &) {
  }
  round.get();
  check();

  // Padding beyond EOF is fine, one missing byte of a matrix is not.
  fs::resize_file(b, d.size() - 1);
  bool failed = false;
  try {
    batch.run(Mode::blocking, 3, spans, store, 0, [](size_t) {});
  } catch (const std::runtime_error &) {
    failed = true;
  }
  EXPECT(failed, "short read did not reach the caller");
  std::ofstream(b, std::ios::binary | std::ios::app).put((char)d.back());
  DiskBacking promotion(reader, 1, layer.read_slot_bytes());
  for (unsigned width : {1, 2}) {
    layer.cache_layout(width);
    std::fill(pieces.begin(), pieces.end(), 0);
    SwapReads{reader.pool(), promotion, priority}.run(Mode::blocking, 3, spans, store, 0, [](size_t) {});
    check();
  }
  fs::remove_all(dir);
  std::puts("PASS: background and blocking expert reads");
}
