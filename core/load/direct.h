// O_DIRECT reads bypass the page cache (ADR-0032). Opening a file fails if its filesystem refuses O_DIRECT.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "util/parallel.h"

namespace engine {

class DirectReader {
 public:
  static constexpr uint64_t kAlign = 4096;
  static constexpr uint64_t kPiece = 1 << 20;
  static constexpr unsigned kThreads = 8;             // the thread count when there is no probe
  static constexpr uint64_t kProbeSpan = 1ull << 30;  // the file size probe_threads needs

  explicit DirectReader(const std::vector<std::string> &paths, unsigned threads = kThreads);
  ~DirectReader();
  DirectReader(const DirectReader &) = delete;
  DirectReader &operator=(const DirectReader &) = delete;

  // The thread count of 4, 8 and 16 that reads the file fastest: 256 MiB each, from different places so the disk's
  // own cache does not serve them. rate: that count's bytes a second. A file under kProbeSpan is not probed: kThreads,
  // and a rate of 0.
  static unsigned probe_threads(const std::string &path, double *rate);
  // The largest of the files, the first on a tie: the one to probe, since a split file's first shard may hold only
  // metadata. Throws when there are none or one cannot be read.
  static std::string largest(const std::vector<std::string> &paths);

  // Bytes a buffer needs to hold the read of [offset, offset + bytes): the range widened to kAlign at both ends.
  // Throws on overflow, including a widened end outside off_t.
  static uint64_t span(uint64_t offset, uint64_t bytes);
  // Reads [offset, offset + bytes) of file into buf, which is kAlign-aligned and holds span(offset, bytes); returns
  // where the range's first byte landed. Thread-safe, and reads on the caller's thread: for several ranges at once,
  // call it from the pool's threads (pool()). Throws on an invalid file index, overflow, I/O error or missing
  // requested bytes. Padding past EOF is unspecified.
  const uint8_t *read_one(uint32_t file, uint64_t offset, uint64_t bytes, uint8_t *buf) const;
  // The same, split into pieces of kPiece read by the pool. Only one pool run at a time.
  const uint8_t *read(uint32_t file, uint64_t offset, uint64_t bytes, uint8_t *buf);
  class ReadPool final : public Pool {
   public:
    using Pool::Pool;
    // Rethrows the first captured exception on the caller after the workers finish.
    void run(uint64_t n, const std::function<void(uint64_t)> &f);
  };
  ReadPool &pool() { return pool_; }
  // Sum of successful calls' widened spans since open. Includes padding past EOF, not a disk traffic counter.
  uint64_t bytes_read() const { return bytes_read_; }

 private:
  std::vector<int> fds_;
  std::vector<std::string> paths_;
  ReadPool pool_;
  mutable std::atomic<uint64_t> bytes_read_{0};
};

// A kAlign-aligned buffer, freed with free().
struct AlignedFree {
  void operator()(uint8_t *p) const;
};
using AlignedBuffer = std::unique_ptr<uint8_t, AlignedFree>;
// Rounds up to a whole block (at least one). Throws on overflow or allocation failure.
AlignedBuffer aligned_buffer(uint64_t bytes);

}  // namespace engine
