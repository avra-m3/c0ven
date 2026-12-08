// Verify the uploaded layout and the cache against ggml's Q8_0 rows.
#include <unistd.h>

#include <bit>
#include <filesystem>
#include <fstream>

#include "load/runs.h"
#include "models/qwen4/dflash_q8.h"
#include "test_util.h"

int main() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("dflash-q8." + std::to_string(getpid()));
  const uint32_t K = 96, rows = 7;
  std::vector<uint16_t> bf(rows * K);
  std::vector<float> fp(bf.size());
  for (size_t i = 0; i < bf.size(); i++) {
    bf[i] = std::bit_cast<uint32_t>(float(int(i % 79) - 40) / float(1 + i % 7)) >> 16;
    fp[i] = std::bit_cast<float>((uint32_t)bf[i] << 16);
  }
  auto pack = [&](const char *cache) { return engine::qwen4::df_q8_projection(bf, K, cache); };
  const auto expected = pack(nullptr);
  std::vector<uint8_t> file(expected.size()), ref(rows * ggml_row_size(GGML_TYPE_Q8_0, K));
  engine::from_runs(QT_Q8_0, expected.data(), rows * K / 32, file.data());
  ggml_quantize_chunk(GGML_TYPE_Q8_0, fp.data(), ref.data(), 0, rows, K, nullptr);
  EXPECT(file == ref, "packed multi-row projection differs from ggml");

  EXPECT(pack(dir.c_str()) == expected, "cold cache");
  const auto path = fs::directory_iterator(dir)->path();
  const auto stamp = fs::file_time_type::clock::now() - std::chrono::hours(12);
  fs::last_write_time(path, stamp);
  const auto before = fs::last_write_time(path);
  EXPECT(pack(dir.c_str()) == expected && fs::last_write_time(path) == before, "warm cache rewritten");
  std::fstream(path, std::ios::in | std::ios::out | std::ios::binary).seekp(-1, std::ios::end).put(char(~expected.back()));
  EXPECT(pack(dir.c_str()) == expected, "corrupt payload accepted");
  fs::resize_file(path, 8);
  EXPECT(pack(dir.c_str()) == expected, "truncated payload accepted");
  bf[0] = 0;
  EXPECT(pack(dir.c_str()) != expected, "stale source accepted");
  EXPECT(pack((path / "unwritable").c_str()) == pack(nullptr), "bad cache prevents in-memory quantisation");
  fs::remove_all(dir);
}
