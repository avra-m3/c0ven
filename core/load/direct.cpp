#include "direct.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>

namespace engine {

namespace {

uint64_t file_size(const std::string &path) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot stat " + path + ": " + std::strerror(errno));
  return (uint64_t)st.st_size;
}

// A short read at EOF can leave the next offset and destination unaligned. Only padding may be missing.
void read_piece(int fd, uint8_t *dst, uint64_t bytes, uint64_t offset, uint64_t end, const std::string &path) {
  const uint64_t required = std::min(bytes, end - offset);
  uint64_t got = 0;
  while (got < required) {
    constexpr uint64_t kMaxRead = 1ull << 30;
    ssize_t n = ::pread(fd, dst + got, std::min(bytes - got, kMaxRead), (off_t)(offset + got));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::runtime_error("reading " + path + ": " + std::strerror(errno));
    got += (uint64_t)n;
    if (!n || got % DirectReader::kAlign) break;
  }
  if (got < required) throw std::runtime_error(path + " is shorter than its tensor table says");
}

}  // namespace

void AlignedFree::operator()(uint8_t *p) const { std::free(p); }

AlignedBuffer aligned_buffer(uint64_t bytes) {
  void *p = nullptr;
  if (bytes > SIZE_MAX - (DirectReader::kAlign - 1)) throw std::overflow_error("staging buffer size overflow");
  bytes = (bytes + (DirectReader::kAlign - 1)) / DirectReader::kAlign * DirectReader::kAlign;
  if (::posix_memalign(&p, DirectReader::kAlign, bytes ? bytes : DirectReader::kAlign) != 0)
    throw std::runtime_error("cannot allocate a staging buffer of " + std::to_string(bytes) + " B");
  return AlignedBuffer(static_cast<uint8_t *>(p));
}

DirectReader::DirectReader(const std::vector<std::string> &paths, unsigned threads, Handles files)
    : files_(files ? std::move(files) : std::make_shared<Files>(paths)),
      fds_(files_->fds_), paths_(files_->paths_), pool_(threads > 0 ? threads - 1 : 0) {
  if (paths.size() > paths_.size() || !std::equal(paths.begin(), paths.end(), paths_.begin()))
    throw std::invalid_argument("different file set for an existing disk reader");
}

DirectReader::Files::Files(const std::vector<std::string> &paths) : paths_(paths) {
  fds_.reserve(paths.size());
  for (const std::string &p : paths) {
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0) {
      for (int f : fds_) ::close(f);
      throw std::runtime_error("cannot open " + p + " with O_DIRECT (ADR-0032): " +
                               std::strerror(errno));
    }
    fds_.push_back(fd);
  }
}

DirectReader::Files::~Files() {
  for (int fd : fds_) ::close(fd);
}

void DirectReader::ReadPool::run(uint64_t n, const std::function<void(uint64_t)> &f) {
  std::atomic_flag failed{};
  std::exception_ptr error;
  Pool::run(n, [&](uint64_t i) {
    if (failed.test(std::memory_order_relaxed)) return;
    try {
      f(i);
    } catch (...) {
      if (!failed.test_and_set()) error = std::current_exception();
    }
  });
  if (error) std::rethrow_exception(error);
}

unsigned DirectReader::probe_threads(const std::string &path, double *rate) {
  constexpr uint64_t kProbe = kProbeSpan / 4;  // each count reads [(1 + i) * kProbe, (2 + i) * kProbe)
  const unsigned counts[] = {4, 8, 16};
  if (rate) *rate = 0;
  if (file_size(path) < kProbeSpan) return kThreads;
  auto buf = aligned_buffer(kProbe);
  unsigned best = kThreads;
  double best_rate = 0;
  for (unsigned i = 0; i < 3; i++) {
    DirectReader r({path}, counts[i]);
    const auto t0 = std::chrono::steady_clock::now();
    r.read(0, (1 + i) * kProbe, kProbe, buf.get());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (kProbe / s > best_rate) best_rate = kProbe / s, best = counts[i];
  }
  if (rate) *rate = best_rate;
  return best;
}

std::string DirectReader::largest(const std::vector<std::string> &paths) {
  if (paths.empty()) throw std::runtime_error("no model files");
  size_t best = 0;
  uint64_t best_size = file_size(paths[0]);
  for (size_t i = 1; i < paths.size(); i++)
    if (const uint64_t n = file_size(paths[i]); n > best_size) best = i, best_size = n;
  return paths[best];
}

uint64_t DirectReader::span(uint64_t offset, uint64_t bytes) {
  constexpr uint64_t limit = std::numeric_limits<off_t>::max() / kAlign * kAlign;
  if (offset > limit || bytes > limit - offset) throw std::overflow_error("direct read range exceeds off_t");
  const uint64_t a = offset / kAlign * kAlign, b = (offset + bytes + (kAlign - 1)) / kAlign * kAlign;
  if (b - a > SIZE_MAX) throw std::overflow_error("direct read span exceeds size_t");
  return b - a;
}

const uint8_t *DirectReader::read_one(uint32_t file, uint64_t offset, uint64_t bytes, uint8_t *buf) const {
  const uint64_t a = offset / kAlign * kAlign, n = span(offset, bytes);
  read_piece(fds_.at(file), buf, n, a, offset + bytes, paths_.at(file));
  bytes_read_ += n;
  return buf + (offset - a);
}

const uint8_t *DirectReader::read(uint32_t file, uint64_t offset, uint64_t bytes, uint8_t *buf) {
  const uint64_t a = offset / kAlign * kAlign, n = span(offset, bytes);
  const int fd = fds_.at(file);
  const auto &path = paths_.at(file);
  const uint64_t pieces = n / kPiece + (n % kPiece != 0);
  pool_.run(pieces, [&](uint64_t i) {
    const uint64_t at = i * kPiece, len = std::min(kPiece, n - at);
    read_piece(fd, buf + at, len, a + at, offset + bytes, path);
  });
  bytes_read_ += n;
  return buf + (offset - a);
}

}  // namespace engine
