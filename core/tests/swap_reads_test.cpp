// Outgoing expert pieces from two shards, with decode reads ahead of them. No model or card.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <stdexcept>

#include "models/shared/qwen-family/swap_reads.h"
#include "test_util.h"

using namespace engine::qwen_family;
using Mode = SwapReads::Mode;

int main() {
  namespace fs = std::filesystem;
  using namespace std::chrono_literals;
  std::string dir = (fs::current_path() / "swap_reads.XXXXXX").string();
  EXPECT(::mkdtemp(dir.data()), "cannot create test directory");
  const std::string a = dir + "/a", b = dir + "/b";
  constexpr size_t bytes = 4096;
  const engine::GgufTensor gate{"gate", QT_BF16, {32, 64, 3}, 0, 32, 3 * bytes};
  const engine::GgufTensor up{"up", QT_BF16, {32, 64, 3}, 0, 64 + gate.bytes, 3 * bytes};
  const engine::GgufTensor down{"down", QT_BF16, {64, 32, 3}, 1, 96, 3 * bytes};
  std::mt19937 rng(123);
  auto shard = [&](const std::string &path, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto &x : v) x = (uint8_t)rng();
    EXPECT(std::ofstream(path, std::ios::binary).write((const char *)v.data(), n), "cannot write shard");
    return v;
  };
  const auto gu = shard(a, up.offset + up.bytes), d = shard(b, down.offset + down.bytes);
  std::vector<uint8_t> pieces(9 * bytes);
  std::vector<ExpertRead> reads;
  for (uint32_t i = 0; i < 3; i++)
    reads.push_back({{&gate, &up, &down}, 2 - i, 1u << i, pieces.data() + 3 * bytes * i});
  auto check = [&] {
    for (const auto &r : reads) {
      const size_t off = r.expert * bytes;
      EXPECT(!std::memcmp(r.piece, gu.data() + gate.offset + off, bytes), "gate");
      EXPECT(!std::memcmp(r.piece + bytes, gu.data() + up.offset + off, bytes), "up");
      const size_t part = 128 / r.down_parts;
      for (size_t row = 0; row < 32; row++)
        for (size_t p = 0; p < r.down_parts; p++)
          EXPECT(!std::memcmp(r.piece + 2 * bytes + (32 * p + row) * part,
                              d.data() + down.offset + off + row * 128 + p * part, part), "down");
    }
  };

  SwapReads reader({a, b});
  ReadPriority priority;
  std::future<void> round;
  std::promise<void> packed;
  auto ready = packed.get_future();
  try {
    priority.decode([&] {
      round = std::async(std::launch::async, [&] {
        reader.run(reads, priority, Mode::background, 1, [&](uint64_t) { packed.set_value(); });
      });
      EXPECT(ready.wait_for(5s) == std::future_status::ready, "decode blocked packing");
      EXPECT(round.wait_for(20ms) == std::future_status::timeout, "expert reads passed decode");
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
    reader.run(reads, priority, Mode::blocking);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  EXPECT(failed, "short read did not reach the caller");
  std::ofstream(b, std::ios::binary | std::ios::app).put((char)d.back());
  std::fill(pieces.begin(), pieces.end(), 0);
  reader.run(reads, priority, Mode::blocking);
  check();
  fs::remove_all(dir);
  std::puts("PASS: background and blocking expert reads");
}
