#include "cpu/arena.h"
#include "util/host_pool.h"

#include <linux/mman.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace engine::cpu {
namespace {

constexpr uint64_t huge = 2ull << 20, gib = 1ull << 30;
constexpr int rw = PROT_READ | PROT_WRITE, anon = MAP_PRIVATE | MAP_ANONYMOUS;

// Each zone lists free blocks by order. Leave 5 GiB for the host to avoid compaction under bindings.
uint64_t thp_budget() {
  std::ifstream f("/proc/buddyinfo");
  if (!f) {
    std::fprintf(stderr, "engine: arena: buddyinfo unavailable; no THP limit\n");
    return UINT64_MAX;
  }
  uint64_t bytes = 0;
  for (std::string line; std::getline(f, line);) {
    std::istringstream words(line);
    std::string node, id, zone, name;
    words >> node >> id >> zone >> name;
    uint64_t count;
    for (int order = 0; words >> count; order++)
      if (order >= 9) bytes += count * (4096ull << order);
  }
  return bytes > 5 * gib ? bytes - 5 * gib : 0;
}

// Reserved pages are still counted as free until faulted. Keep mmap's reservation:
// MAP_NORESERVE could instead fail with SIGBUS while the loader writes.
void *try_pool(uint64_t bytes, uint64_t page) {
  if (bytes % page) return MAP_FAILED;
  const auto dir = "/sys/kernel/mm/hugepages/hugepages-" + std::to_string(page / 1024) + "kB/";
  uint64_t free, reserved;
  const char *why;
  if (!(std::ifstream(dir + "free_hugepages") >> free) || !(std::ifstream(dir + "resv_hugepages") >> reserved))
    why = "pool counters unavailable";
  else if (free < reserved || free - reserved < bytes / page)
    why = "too few unreserved pages";
  else {
    const int size = page == gib ? MAP_HUGE_1GB : MAP_HUGE_2MB;
    void *m = mmap(nullptr, bytes, rw, anon | MAP_HUGETLB | size, -1, 0);
    if (m != MAP_FAILED) return m;
    why = std::strerror(errno);
  }
  std::fprintf(stderr, "engine: arena: HugeTLB %" PRIu64 " MiB: %s\n", page >> 20, why);
  return MAP_FAILED;
}

uint8_t *aligned_piece(uint64_t bytes) {
  auto *m = static_cast<uint8_t *>(mmap(nullptr, bytes + huge, rw, anon, -1, 0));
  if (m == MAP_FAILED) throw std::runtime_error("anon_arena: mmap of a piece failed");
  const uint64_t prefix = -reinterpret_cast<uintptr_t>(m) % huge;
  if (prefix) munmap(m, prefix);
  munmap(m + prefix + bytes, huge - prefix);
  return m + prefix;
}

}  // namespace

Arena::Arena(uint64_t piece_bytes, Policy policy, uint64_t explicit_bytes, HostPool *pool)
    : pool_(pool), bytes_(piece_bytes), policy_(policy), explicit_left_(explicit_bytes) {
  if (!bytes_ || bytes_ > SIZE_MAX - huge || bytes_ % sysconf(_SC_PAGESIZE))
    throw std::invalid_argument("anon_arena: invalid piece size");
}

Arena::~Arena() {
  for (const Piece &p : pieces_)
    if (p.owned && (!pool_ || !pool_->contains(p.at))) munmap(p.at, bytes_);
}

std::function<void()> Arena::borrow(Arena &from, uint32_t index) {
  const auto &p = from.pieces_.at(index);
  if (&from == this || bytes_ != from.bytes_ || !p.owned || !pool_ || !from.pool_)
    throw std::invalid_argument("invalid arena loan");
  const auto next = pieces_.size();
  if (from.pool_->contains(p.at)) {
    auto commit = pool_->borrow_piece(*from.pool_, p.at);
    pieces_.push_back({p.at, 0, false});
    return commit;
  }
  pieces_.push_back({p.at, 0, p.thp, false});
  return [this, &from, index, next] {
    from.pieces_[index].owned = false;
    pieces_[next].owned = true;
  };
}

Arena::Piece Arena::new_piece() {
  if (pieces_.empty() && policy_ == Policy::thp) thp_left_ = thp_budget();
  if (explicit_left_ && (explicit_left_ < bytes_ || bytes_ % huge)) {
    std::fprintf(stderr, "engine: arena: HugeTLB budget or page size cannot fit a whole piece\n");
    explicit_left_ = 0;
  }
  if (explicit_left_ >= bytes_) {
    void *m = nullptr;
    if (pool_) {
      if (bytes_ % pool_->huge_page_size() == 0) m = pool_->alloc_arena_piece(bytes_, pieces_.size());
    } else {
      m = try_pool(bytes_, gib);
      if (m == MAP_FAILED) m = try_pool(bytes_, huge);
    }
    if (m && m != MAP_FAILED) {
      explicit_left_ -= bytes_;
      return {static_cast<uint8_t *>(m), 0, false};  // HugeTLB pages cannot swap
    }
    explicit_left_ = 0;
  }

  auto *at = aligned_piece(bytes_);
  // Swapping a page out drops its bindings. Lock on first touch by the loader.
  if (mlock2(at, bytes_, MLOCK_ONFAULT) != 0) {
    const int e = errno;
    if (!std::getenv("ENGINE_UNLOCKED_ARENA")) {
      munmap(at, bytes_);
      throw std::runtime_error(std::string("anon_arena: the arena cannot be locked in memory (mlock2: ") +
                               std::strerror(e) +
                               "); run the container with --ulimit memlock=-1:-1, or set ENGINE_UNLOCKED_ARENA=1 "
                               "to load it unlocked");
    }
    if (!lock_errno_) {
      lock_errno_ = e;
      std::fprintf(stderr, "engine: arena: mlock2: %s; ENGINE_UNLOCKED_ARENA permits unlocked memory\n",
                   std::strerror(e));
    }
  }
  const bool thp = bytes_ >= huge && (policy_ == Policy::request_thp || thp_left_ >= bytes_);
  if (!thp && policy_ != Policy::ordinary) {
    std::fprintf(stderr, "engine: arena: ordinary pages: %s\n",
                 bytes_ < huge ? "piece smaller than 2 MiB" : "THP budget exhausted after 5 GiB reserve");
    policy_ = Policy::ordinary;
  }
  if (thp && policy_ == Policy::thp) thp_left_ -= bytes_;
  if (madvise(at, bytes_, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE))
    std::fprintf(stderr, "engine: arena: %s: %s\n", thp ? "MADV_HUGEPAGE" : "MADV_NOHUGEPAGE", std::strerror(errno));
  return {at, 0, thp};
}

uint64_t Arena::piece_budget(uint64_t piece_bytes, uint64_t need, uint64_t count) {
  if (!need || need > piece_bytes) throw std::invalid_argument("anon_arena: invalid allocation size");
  // A slot cannot straddle pieces, so each full piece loses its unused tail.
  const auto per_piece = piece_bytes / need;
  const auto pieces = count / per_piece + (count % per_piece != 0);
  if (pieces > UINT64_MAX / piece_bytes) throw std::overflow_error("anon_arena: piece budget overflow");
  return pieces * piece_bytes;
}

uint8_t *Arena::allocate(uint64_t need) {
  if (!need || need > bytes_) throw std::invalid_argument("anon_arena: invalid allocation size");
  if (pieces_.empty() || bytes_ - pieces_.back().used < need) {
    // Grow the vector before acquiring a mapping.
    if (pieces_.size() == pieces_.capacity()) pieces_.reserve(2 * pieces_.size() + 1);
    pieces_.push_back(new_piece());
  }
  Piece &p = pieces_.back();
  p.used += need;
  return p.at + (p.used - need);
}

Arena::Backing Arena::backing() const {
  std::ifstream f("/proc/self/smaps");
  Backing result;
  uint64_t covered = 0, span = 0;
  uint64_t rss = 0, thp = 0, priv = 0, shared = 0, page = 0;
  for (std::string line; std::getline(f, line);) {
    const char *s = line.c_str();
    uintptr_t lo, hi;
    if (std::sscanf(s, "%" SCNxPTR "-%" SCNxPTR, &lo, &hi) == 2) {
      // One VMA may cover several pieces or part of one. smaps cannot apportion
      // resident bytes if a neighbour outside this arena shares the VMA.
      uint64_t overlap = 0;
      for (const Piece &p : pieces_) {
        const auto at = reinterpret_cast<uintptr_t>(p.at);
        if (at < hi && lo < at + bytes_) overlap += std::min(hi, at + bytes_) - std::max(lo, at);
      }
      if (overlap && overlap != hi - lo) return {};
      span = overlap;
      rss = thp = priv = shared = page = UINT64_MAX;
    } else if (span) {
      std::sscanf(s, "KernelPageSize: %" SCNu64, &page);
      std::sscanf(s, "Rss: %" SCNu64, &rss);
      std::sscanf(s, "AnonHugePages: %" SCNu64, &thp);
      std::sscanf(s, "Private_Hugetlb: %" SCNu64, &priv);
      std::sscanf(s, "Shared_Hugetlb: %" SCNu64, &shared);
      if (!line.starts_with("VmFlags:")) continue;
      if (std::max({rss, thp, priv, shared, page}) == UINT64_MAX || thp > rss) return {};
      // Linux excludes HugeTLB from Rss, but includes AnonHugePages.
      result.thp += thp * 1024;
      result.ordinary += (rss - thp) * 1024;
      if (page == gib / 1024) result.hugetlb_1g += (priv + shared) * 1024;
      else if (page == huge / 1024) result.hugetlb_2m += (priv + shared) * 1024;
      else if (priv || shared) return {};
      covered += span;
      span = 0;
    }
  }
  if (f.bad() || covered != pieces_.size() * bytes_) return {};
  result.known = true;
  return result;
}

void Arena::settle() {
  const auto start = std::chrono::steady_clock::now();
  int error = 0;
  uint64_t failed = 0;
  for (const Piece &p : pieces_)
    if (p.thp)
      for (uint64_t o = 0; o + huge <= p.used; o += huge)
        if (madvise(p.at + o, huge, MADV_COLLAPSE)) {
          if (!error) error = errno;
          failed++;
        }
  if (error)
    std::fprintf(stderr, "engine: arena: %" PRIu64 " MADV_COLLAPSE failures; first: %s\n", failed, std::strerror(error));
  const Backing b = backing();
  const std::string lock = lock_errno_ ? std::string("not locked (mlock2: ") + std::strerror(lock_errno_) +
                                            "), so the kernel may swap it out"
                                      : "locked in memory";
  std::fprintf(stderr, "engine: the arena: %.2f s; %s; ",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), lock.c_str());
  if (b.known)
    std::fprintf(stderr, "resident bytes: HugeTLB 1 GiB %" PRIu64 ", HugeTLB 2 MiB %" PRIu64 ", THP %" PRIu64
                         ", ordinary %" PRIu64 "\n", b.hugetlb_1g, b.hugetlb_2m, b.thp, b.ordinary);
  else
    std::fprintf(stderr, "backing unknown: incomplete /proc/self/smaps or VMA shared with other memory\n");
}

}  // namespace engine::cpu
