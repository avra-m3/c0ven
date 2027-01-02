// CPU-only. Run --hugetlb-1g separately with --ulimit memlock=-1:-1.
#include "cpu/arena.h"
#include "util/host_pool.h"

#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using engine::cpu::Arena;
using Policy = Arena::Policy;
constexpr uint64_t huge = 2ull << 20, gib = 1ull << 30;

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

uint64_t counter(const char *path, std::string_view key) {
  std::ifstream f(path);
  for (std::string line; std::getline(f, line);)
    if (line.starts_with(key)) return 1024 * std::stoull(line.substr(key.size()));
  throw std::runtime_error("missing counter: " + std::string(key));
}

// Compare the arena's per-mapping report against process-wide kernel counters.
struct Totals {
  uint64_t locked = counter("/proc/self/status", "VmLck:");
  uint64_t pool = counter("/proc/self/status", "HugetlbPages:");
  uint64_t thp = counter("/proc/self/smaps_rollup", "AnonHugePages:");
  bool operator==(const Totals &) const = default;
};

void piece_budget() {
  check(Arena::piece_budget(gib, huge, 512) == gib, "extra piece for exact fit");
  check(Arena::piece_budget(gib, huge, 513) == 2 * gib, "missing partial piece");
  // Three slots fit per piece. Seven slots total less than two pieces but need three.
  const uint64_t need = huge / 4 + 256;
  Arena arena(huge, Policy::ordinary);
  for (unsigned count = 0; count <= 7; ++count) {
    if (count) arena.allocate(need);
    const auto budget = Arena::piece_budget(huge, need, count);
    const auto mapped = arena.pieces().size() * huge;
    if (budget != mapped)
      throw std::runtime_error(std::to_string(count) + " slots: budget " + std::to_string(budget) +
                               ", mapped " + std::to_string(mapped));
  }
  try {
    Arena::piece_budget(gib, gib, UINT64_MAX);
  } catch (const std::overflow_error &) {
    return;
  }
  throw std::runtime_error("piece budget wrapped");
}

// A later swap can need another piece after prompt copies have bound the first.
void growth() {
  Arena arena(huge, Policy::ordinary);
  auto *first = arena.allocate(256);
  *first = 42;
  check(arena.allocate(huge - 256) == first + 256, "unexpected gap inside piece");
  arena.settle();
  auto *next = arena.allocate(256);
  *next = 17;
  check(arena.pieces().size() == 2 && *first == 42 && *next == 17, "growth changed bound data");
  try {
    arena.allocate(huge + 1);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("oversized allocation accepted");
}

void loan() {
  engine::HostPool next;
  Arena output(huge, Policy::ordinary, 0, &next);
  uint8_t *address;
  {
    engine::HostPool old;
    Arena input(huge, Policy::ordinary, 0, &old);
    address = input.allocate(huge);
    *address = 7;
    {
      Arena aborted(huge, Policy::ordinary, 0, &next);
      (void)aborted.borrow(input, 0);
      check(aborted.remaining() == huge, "loan inherited the old cursor");
    }
    check(*address == 7, "rollback released the source");
    auto commit = output.borrow(input, 0);
    check(output.allocate(256) == address && output.remaining() == huge - 256, "loan lost its address");
    commit();
  }
  check(*address == 7 && output.allocate(huge - 256) == address + 256, "source released the adopted piece");
}

void probe(const char *name, Policy policy, uint64_t bytes, unsigned count, uint64_t budget = 0) {
  std::fprintf(stderr, "arena_test: %s\n", name);
  const long page = sysconf(_SC_PAGESIZE);
  check(page > 0, "invalid page size");
  const Totals before;
  {
    Arena arena(bytes, policy, budget);
    std::vector<uint8_t *> data(count);
    for (unsigned i = 0; i < count; ++i) {
      data[i] = arena.allocate(bytes);
      check(reinterpret_cast<uintptr_t>(data[i]) % huge == 0, "unaligned piece");
      for (uint64_t j = 0; j < bytes; j += page) data[i][j] = uint8_t(1 + i + j / page % 251);
    }
    arena.settle();
    check(arena.pieces().size() == count, "wrong piece count");
    for (unsigned i = 0; i < count; ++i) {
      const auto &p = arena.pieces()[i];
      check(p.at == data[i] && p.used == bytes, "piece changed across rollover");
      if (policy != Policy::thp) check(p.thp == (policy == Policy::request_thp), "wrong THP advice");
      for (uint64_t j = 0; j < bytes; j += page)
        check(data[i][j] == 1 + i + j / page % 251, "page contents changed");
    }
    const auto b = arena.backing();
    const auto pool = b.hugetlb_1g + b.hugetlb_2m;
    check(b.known && pool + b.thp + b.ordinary == count * bytes, "incomplete resident backing");
    check(pool <= budget && pool % bytes == 0 && b.hugetlb_1g % gib == 0, "invalid HugeTLB allocation");
    if (policy == Policy::ordinary) check(b.ordinary == count * bytes, "expected ordinary pages");
    const Totals live;
    check(live.locked == before.locked + b.thp + b.ordinary, "VmLck mismatch");
    check(live.pool == before.pool + pool && live.thp == before.thp + b.thp, "huge page counts disagree");
    if (budget && pool == 0) std::fprintf(stderr, "arena_test: HugeTLB unavailable; locked fallback\n");
  }
  check(Totals{} == before, "memory counters did not return to baseline");
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--hugetlb-1g") {
    probe("1 GiB HugeTLB", Policy::thp, gib, 1, gib);
  } else {
    check(argc == 1, "usage: arena_test [--hugetlb-1g]");
    piece_budget();
    growth();
    loan();
    probe("direct THP", Policy::request_thp, huge, 1);
    probe("ordinary rollover", Policy::ordinary, huge, 2);
    probe("budgeted THP", Policy::thp, huge, 1);
    probe("2 MiB HugeTLB then fallback", Policy::thp, huge, 2, huge);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "arena_test: %s\n", e.what());
  return 1;
}
