// Q8_0 DFlash projection weights in the card's runs layout.
#include "dflash_q8.h"

#include <fcntl.h>
#include <unistd.h>

#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "ggml.h"
#include "load/runs.h"
#include "quant.h"

namespace engine::qwen4 {
namespace {

// Hash 8-byte words then the final bytes. The input key includes this card's actual slice after splitting.
uint64_t hash(const void *data, size_t n, uint64_t h) {
  auto *p = static_cast<const uint8_t *>(data);
  while (n >= 8) {
    uint64_t word;
    std::memcpy(&word, p, 8);
    h = (h ^ word) * 1099511628211ull;
    p += 8;
    n -= 8;
  }
  while (n--) h = (h ^ *p++) * 1099511628211ull;
  return h;
}
}  // namespace

std::vector<uint8_t> df_q8_projection(std::span<const uint16_t> source, uint32_t K, const char *cache) {
  if (!K || K % 32 || source.empty() || source.size() % K)
    throw std::invalid_argument("DFlash Q8_0 projections require whole rows of 32-value blocks");
  const size_t rows = source.size() / K, stride = ggml_row_size(GGML_TYPE_Q8_0, K);
  std::vector<uint8_t> packed(rows * stride);
  uint64_t key = 0;
  std::string path;
  if (cache && *cache) {
    key = hash(source.data(), source.size_bytes(), K);
    path = std::string(cache) + "/dflash-q8-v1-" + std::to_string(key) + ".bin";
    if (FILE *in = std::fopen(path.c_str(), "rb")) {
      uint64_t digest;
      const bool valid = std::fread(&digest, sizeof digest, 1, in) == 1 &&
                         std::fread(packed.data(), 1, packed.size(), in) == packed.size() &&
                         std::fgetc(in) == EOF && !std::ferror(in) && digest == hash(packed.data(), packed.size(), key);
      ::posix_fadvise(::fileno(in), 0, 0, POSIX_FADV_DONTNEED);
      std::fclose(in);
      if (valid) return packed;
    }
  }

  // ggml quantises whole rows. The card keeps the codes of every block in one run and their scales in another.
  std::vector<float> row(K);
  std::vector<uint8_t> blocks(rows * stride);
  for (size_t r = 0; r < rows; r++) {
    for (size_t j = 0; j < K; j++) row[j] = std::bit_cast<float>((uint32_t)source[r * K + j] << 16);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), blocks.data() + r * stride, 0, 1, K, nullptr);
  }
  to_runs(QT_Q8_0, {{blocks.data(), stride, 0, rows, 0, K / 32}}, packed.data());
  if (!path.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(cache, ec);
    std::string tmp = path + ".XXXXXX";
    int fd = ::mkstemp(tmp.data());
    if (fd >= 0) {
      const uint64_t digest = hash(packed.data(), packed.size(), key);
      bool ok = ::write(fd, &digest, sizeof digest) == (ssize_t)sizeof digest;
      size_t pos = 0;
      while (ok && pos < packed.size()) {
        ssize_t n = ::write(fd, packed.data() + pos, packed.size() - pos);
        if (n > 0) pos += n;
        else ok = false;
      }
      ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      if (::close(fd) != 0 || !ok || ::rename(tmp.c_str(), path.c_str()) != 0) ::unlink(tmp.c_str());
    }
  }
  return packed;
}
}  // namespace engine::qwen4
