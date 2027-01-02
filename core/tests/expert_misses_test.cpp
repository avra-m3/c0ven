// Lease lifetime with a real one-slot ring and an overlapped pair of batches.
#include <unistd.h>

#include <array>
#include <future>
#include <latch>
#include <stdexcept>
#include <string>

#include "load/direct.h"
#include "models/shared/expert_misses.h"
#include "test_util.h"

namespace {
using namespace engine;
using shared::MissLeases;

auto parts(uint32_t id) { return std::array{DiskSpan{0, id, 1}}; }

void synchronous(DiskBacking &disk) {
  MissLeases owner(&disk);
  const MissLeases::Request rows[] = {{0, 0}, {0, 1}};
  try {
    owner.gather(rows, [](uint32_t) { return parts(4096); }, [](size_t, const auto &) {});
    EXPECT(false, "short read");
  } catch (const std::runtime_error &) {
  }
  const uint8_t *first = nullptr;
  owner.gather(rows, parts, [&](size_t row, const auto &lease) {
    if (!row) first = lease.part(0).data();
    EXPECT(first == lease.part(0).data() && *first == 0, "lost first lease");
  });
  try {
    disk.acquire(parts(1));
    EXPECT(false, "retired borrowed lease");
  } catch (const std::runtime_error &) {
  }
  owner.retire();
  owner.gather(rows, [](uint32_t) { return parts(1); },
               [](size_t, const auto &lease) { EXPECT(lease.part(0).front() == 1, "stale bank lease"); });
}

void streams(DiskBacking &disk) {
  EXPECT(disk.stream_slots(1, 3) == std::min(disk.capacity(), size_t(2)), "spans did not scale stream window");
  try {
    (void)disk.stream_slots(1, 0);
    EXPECT(false, "accepted zero spans per slot");
  } catch (const std::invalid_argument &) {
  }
  std::latch start{2};
  auto rank = [&](uint32_t first) {
    MissLeases owner(&disk, disk.stream_slots(2));
    const uint32_t ids[] = {first, first + 1, first + 2, first + 3};
    size_t at = 0;
    start.arrive_and_wait();
    owner.prefetch(ids, parts);
    auto moved = std::move(owner);
    owner.consume(parts, [](auto, auto &, double) { EXPECT(false, "moved-from owner still active"); });
    moved.consume(parts, [&](auto batch, const auto &weights, double) {
      for (size_t i = 0; i < batch.size(); ++i)
        EXPECT(weights.leases[i].part(0).front() == ids[at++], "ranks exchanged leases");
    });
    EXPECT(at == std::size(ids), "incomplete rank");
  };
  auto other = std::async(std::launch::async, rank, 7);
  rank(0);
  other.get();
}

void gather(DiskBacking &disk) {
  MissLeases owner(&disk);
  using Request = MissLeases::Request;
  const Request rows[] = {{3, 7}, {1, 2}, {3, 4}};
  const Request bad[] = {{1, 0}, {4096, 1}};
  auto unused = [](auto, auto &) { EXPECT(false, "published an incomplete bank"); };
  try {
    owner.gather(bad, parts, unused);
    EXPECT(false, "missing read error");
  } catch (const std::runtime_error &) {
  }
  size_t issued = 0, bound = 0;
  const auto resolve = [&](uint32_t id) {
    EXPECT(issued < 2 && id == rows[issued].id, "duplicate or reordered expert");
    ++issued;
    return parts(id);
  };
  const uint8_t *first = nullptr;
  owner.gather(rows, resolve, [&](size_t row, const auto &lease) {
    const auto p = lease.part(0).data();
    EXPECT(row == rows[bound].index && *p == rows[bound].id, "changed row binding");
    if (bound == 0) first = p;
    if (bound == 2) EXPECT(first == p, "duplicate ID borrowed a second slot");
    ++bound;
  });
  EXPECT(issued == 2 && bound == 3 && *first == 3, "lost a borrowed plane");
  owner.retire();
}

void grouped(DiskBacking &disk) {
  constexpr uint32_t ids[] = {3, 5, 1, 2, 0};
  auto idle = [&] {
    std::vector<DiskBacking::Lease> all;
    for (size_t i = 0; i < disk.capacity(); ++i) all.push_back(disk.acquire(parts(0)));
  };
  { MissLeases abandoned(&disk); abandoned.prefetch(ids, parts); }
  idle();
  MissLeases owner(&disk);
  owner.prefetch(ids, parts);
  owner.retire();
  idle();
  const uint32_t bad[] = {4096};
  owner.prefetch(bad, parts);
  try {
    owner.consume(parts, [](auto, auto &, double) { EXPECT(false, "used failed read"); });
    EXPECT(false, "ignored read failure");
  } catch (const std::runtime_error &) {
  }
  idle();
  owner.prefetch(ids, parts);
  try {
    owner.consume(parts, [](auto, auto &, double) { throw std::domain_error("consumer failed"); });
    EXPECT(false, "ignored consumer failure");
  } catch (const std::domain_error &) {
  }
  idle();
  size_t issued = 0, used = 0;
  auto resolve = [&](uint32_t id) {
    EXPECT(ids[issued++] == id, "changed read order");
    return parts(id);
  };
  owner.prefetch(ids, resolve);
  EXPECT(issued == std::max<size_t>(1, disk.capacity() / 2), "first read not started");
  owner.consume(resolve, [&](auto batch, const DiskBacking::Batch &b, double wait) {
    EXPECT(wait >= 0 && b.leases.size() == batch.size(), "bad completion");
    if (disk.capacity() > 1 && used + batch.size() < std::size(ids))
      EXPECT(issued > used + batch.size(), "next read did not overlap current consumer");
    for (size_t j = 0; j < batch.size(); ++j) {
      EXPECT(ids[used++] == batch[j] && b.leases[j].part(0).front() == batch[j], "reordered planes");
    }
  });
  EXPECT(used == std::size(ids) && issued == used, "missing or repeated reads");
  idle();
}
}  // namespace

int main() {
  MissLeases hits(nullptr);
  hits.gather({}, parts, [](auto, auto &) { EXPECT(false, "bound an empty job"); });
  hits.prefetch({}, parts);
  hits.consume(parts, [](auto, auto &, double) { EXPECT(false, "empty work"); });
  char path[] = "miss-leases.XXXXXX";
  const int fd = mkstemp(path);
  std::array<uint8_t, 4096> data;
  for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i);
  EXPECT(fd >= 0 && write(fd, data.data(), data.size()) == ssize_t(data.size()), "writing expert shard");
  close(fd);
  try {
    DirectReader reader({path}, 2);
    unlink(path);
    DiskBacking one(reader, 1, 4096);
    synchronous(one);
    grouped(one);
    DiskBacking two(reader, 2, 4096);
    streams(two);
    DiskBacking four(reader, 4, 4096);
    streams(four);
    grouped(four);
    gather(four);
  } catch (const std::runtime_error &e) {
    unlink(path);
    if (std::string(e.what()).find("with O_DIRECT") != std::string::npos) return test::skip(e.what());
    throw;
  }
}
