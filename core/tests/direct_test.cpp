// Level 1 (docs/TESTING.md): probe selection, direct reads and scratch lifetime on temporary shards.
// --span PATH OFFSET BYTES [PATH OFFSET BYTES ...] checks caller-supplied ranges against plain pread.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <latch>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "load/backing.h"
#include "load/direct.h"
#include "test_util.h"

using engine::DirectReader;
using engine::DiskBacking;
using engine::DiskSpan;

namespace {

// A sparse file of bytes bytes at path.
void make_file(const std::string &path, uint64_t bytes) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  EXPECT(fd >= 0, "cannot create %s", path.c_str());
  EXPECT(::ftruncate(fd, (off_t)bytes) == 0, "cannot size %s", path.c_str());
  ::close(fd);
}

void write_shard(const std::string &path, size_t bytes, unsigned base) {
  std::vector<uint8_t> data(bytes);
  for (size_t i = 0; i < bytes; ++i) data[i] = uint8_t(base + i % 127);
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  EXPECT(fd >= 0 && ::write(fd, data.data(), bytes) == ssize_t(bytes), "writing %s", path.c_str());
  EXPECT(::close(fd) == 0, "closing %s", path.c_str());
}

void compare(const char *what, const std::string &path, DiskSpan s, std::span<const uint8_t> actual) {
  EXPECT(actual.size() == s.bytes, "%s: wrong length %zu", what, actual.size());
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  EXPECT(fd >= 0, "opening %s", path.c_str());
  uint8_t buf[65536];
  for (size_t at = 0; at < actual.size();) {
    const ssize_t n = ::pread(fd, buf, std::min(sizeof buf, actual.size() - at), off_t(s.offset + at));
    if (n < 0 && errno == EINTR) continue;
    EXPECT(n > 0, "plain pread %s at %zu", path.c_str(), size_t(s.offset + at));
    EXPECT(std::memcmp(buf, actual.data() + at, n) == 0, "%s: mismatch in %s at block %zu", what, path.c_str(), at);
    at += n;
  }
  ::close(fd);
  std::printf("PASS: %s %s +%zu matches pread (%zu B)\n", what, path.c_str(), size_t(s.offset), actual.size());
}

template <class Error = std::exception>
void rejects(const char *what, size_t bytes, auto attempt) {
  try {
    attempt();
  } catch (const Error &) {
    std::printf("PASS: rejected %s (%zu B)\n", what, bytes);
    return;
  }
  EXPECT(false, "accepted %s (%zu B)", what, bytes);
}

void check_reads(const std::string &a, const std::string &b) {
  constexpr size_t end = DirectReader::kPiece + 8197;
  write_shard(a, end, 1);
  write_shard(b, 16384, 128);
  DirectReader reader({a, b}, 2);
  const DiskSpan large{0, 37, end - 37};
  for (bool single : {false, true}) {
    auto buf = engine::aligned_buffer(DirectReader::span(large.offset, large.bytes + 1));
    auto read = [&](size_t bytes) {
      return single ? reader.read_one(0, large.offset, bytes, buf.get())
                    : reader.read(0, large.offset, bytes, buf.get());
    };
    compare(single ? "read_one to EOF" : "threaded to EOF", a, large, {read(large.bytes), large.bytes});
    rejects(single ? "short read_one" : "short threaded read", large.bytes + 1, [&] { read(large.bytes + 1); });
  }

  DiskBacking backing(reader, 1, 3 * DirectReader::kAlign);
  const DiskSpan pair[] = {{0, 4093, 4011}, {0, 12345, 53}};
  const DiskSpan edge[] = {{0, end - 71, 71}, {1, 0, 173}};
  DiskBacking ring(reader, 2, 3 * DirectReader::kAlign);
  {
    auto batch = ring.prefetch({{pair[0], pair[1]}, {edge[0], edge[1]}}).get();
    compare("prefetched first scale", a, pair[1], batch.leases.at(0).part(1));
    compare("prefetched next shard", b, edge[1], batch.leases.at(1).part(1));
    rejects<std::runtime_error>("reuse during prefetch consumption", 4011, [&] { ring.acquire(pair); });
  }
  std::latch ready(1), finish(1);
  std::thread worker;
  {
    auto lease = backing.acquire(pair);
    worker = std::thread([&, held = std::move(lease)] {
      ready.count_down();
      finish.wait();
      compare("delayed weight", a, pair[0], held.part(0));
      compare("delayed scale", a, pair[1], held.part(1));
    });
  }
  ready.wait();
  rejects<std::runtime_error>("reuse during CPU work", edge[0].bytes + edge[1].bytes, [&] { backing.acquire(edge); });
  finish.count_down();
  worker.join();
  {
    auto lease = backing.acquire(edge);
    compare("reuse after completion, shard tail", a, edge[0], lease.part(0));
    compare("next shard head", b, edge[1], lease.part(1));
  }
  const DiskSpan too_big[] = {{0, 4095, 2}, {1, 4095, 2}};
  const DiskSpan overflow[] = {{0, UINT64_MAX - 3, 8}};
  rejects("over capacity after alignment (16384 B)", 4, [&] { backing.acquire(too_big); });
  rejects("offset overflow", 8, [&] { backing.acquire(overflow); });
  EXPECT(::truncate(a.c_str(), end - 1) == 0, "truncating %s", a.c_str());
  rejects<std::runtime_error>("truncated prefetch", 71, [&] { ring.prefetch({{edge[1]}, {edge[0]}}).get(); });
  auto retry = ring.prefetch({{edge[1]}, {pair[0]}}).get();
  compare("second slot after prefetch error", a, pair[0], retry.leases.at(1).part(0));
  const DiskSpan truncated[] = {edge[1], edge[0]};
  rejects("truncated shard tail", edge[0].bytes, [&] { backing.acquire(truncated); });
  compare("reuse after failed read", b, edge[1], backing.acquire(std::span(edge).last(1)).part(0));
  auto retained = [&] {
    DirectReader temporary({b}, 1);
    DiskBacking staging(temporary, 1, DirectReader::kAlign);
    const DiskSpan head[] = {{0, 0, edge[1].bytes}};
    return staging.acquire(head);
  }();
  compare("completion after backing destruction", b, edge[1], retained.part(0));
}

uint64_t number(const char *arg) {
  uint64_t value;
  const char *end = arg + std::strlen(arg);
  const auto result = std::from_chars(arg, end, value);
  EXPECT(result.ec == std::errc{} && result.ptr == end, "invalid number: %s", arg);
  return value;
}

int check_spans(int argc, char **argv) {
  EXPECT(argc >= 5 && (argc - 2) % 3 == 0 && std::strcmp(argv[1], "--span") == 0,
         "usage: direct_test --span PATH OFFSET BYTES [PATH OFFSET BYTES ...]");
  std::vector<std::string> paths;
  std::vector<DiskSpan> spans;
  uint64_t capacity = 0;
  for (int i = 2; i < argc; i += 3) {
    const DiskSpan s{uint32_t(paths.size()), number(argv[i + 1]), number(argv[i + 2])};
    paths.emplace_back(argv[i]);
    const auto size = std::filesystem::file_size(paths.back());
    EXPECT(s.bytes && s.offset <= size && s.bytes <= size - s.offset, "invalid range in %s", argv[i]);
    const auto padded = DirectReader::span(s.offset, s.bytes);
    EXPECT(padded <= UINT64_MAX - capacity, "total size overflow");
    capacity += padded;
    spans.push_back(s);
  }
  DirectReader reader(paths);
  DiskBacking backing(reader, 1, capacity);
  auto lease = backing.acquire(spans);
  for (size_t i = 0; i < spans.size(); ++i) compare("span", paths[i], spans[i], lease.part(i));
  return 0;
}

}  // namespace

int main(int argc, char **argv) try {
  if (argc > 1) return check_spans(argc, argv);
  namespace fs = std::filesystem;
  std::string tmpl = (fs::current_path() / "direct_test.XXXXXX").string();
  EXPECT(::mkdtemp(tmpl.data()) != nullptr, "cannot make a temporary directory");
  const std::string dir = tmpl;
  const std::string meta = dir + "/m-00001-of-00003.gguf", a = dir + "/m-00002-of-00003.gguf",
                    b = dir + "/m-00003-of-00003.gguf";

  // A split file whose first shard holds only metadata: the largest shard is probed, the first of equal ones.
  make_file(meta, 6u << 20);
  make_file(a, DirectReader::kProbeSpan);
  make_file(b, DirectReader::kProbeSpan);
  EXPECT(DirectReader::largest({meta, a, b}) == a, "the largest of equal shards is not the first");
  make_file(b, DirectReader::kProbeSpan + 4096);
  EXPECT(DirectReader::largest({meta, a, b}) == b, "the largest shard is not chosen");
  EXPECT(DirectReader::largest({meta}) == meta, "one file is not its own largest");
  bool threw = false;
  try {
    DirectReader::largest({});
  } catch (const std::runtime_error &) {
    threw = true;
  }
  EXPECT(threw, "no files did not throw");
  threw = false;
  try {
    DirectReader::largest({meta, dir + "/missing.gguf"});
  } catch (const std::runtime_error &) {
    threw = true;
  }
  EXPECT(threw, "a missing file did not throw");

  // A file shorter than the probe's reads is not probed: the default count, a rate of 0, nothing thrown.
  for (const uint64_t bytes : {uint64_t(0), uint64_t(6u << 20), DirectReader::kProbeSpan - 4096}) {
    make_file(meta, bytes);
    double rate = -1;
    const unsigned n = DirectReader::probe_threads(meta, &rate);
    EXPECT(n == DirectReader::kThreads && rate == 0, "a file of %llu B: %u threads at %f B/s",
           (unsigned long long)bytes, n, rate);
  }

  // A file of exactly the probe's span is probed: one of its counts, at a rate above 0.
  int status = 0;
  try {
    double rate = 0;
    const unsigned n = DirectReader::probe_threads(a, &rate);
    EXPECT((n == 4 || n == 8 || n == 16) && rate > 0, "a file of the probe's span: %u threads at %f B/s", n, rate);
    std::printf("PASS: the largest shard is probed; a short file gets %u threads; a full one %u\n",
                DirectReader::kThreads, n);
    check_reads(a, b);
  } catch (const std::runtime_error &e) {
    // A filesystem that refuses O_DIRECT (ADR-0032) cannot run the full probe; any other error fails.
    if (std::string(e.what()).find("O_DIRECT") == std::string::npos) {
      fs::remove_all(dir);
      throw;
    }
    status = test::skip(std::string("the full probe: ") + e.what());
  }
  fs::remove_all(dir);
  return status;
} catch (const std::exception &e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
