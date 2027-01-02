// Process-owned host memory. Each piece starts on a 2 MiB boundary.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace engine {
class HostPool;
}

namespace engine::cpu {

class Arena {
 public:
  enum class Policy {
    thp,          // Leave 5 GiB of free huge blocks for the host.
    request_thp,  // Request THP without the buddyinfo limit for small, directed allocations.
    ordinary      // Ask the kernel to keep these pieces in small pages.
  };
  struct Piece {
    uint8_t *at;
    uint64_t used;
    bool thp;  // eligible for collapse
    bool owned = true;
  };
  struct Backing {
    bool known = false;
    uint64_t hugetlb_1g = 0, hugetlb_2m = 0, thp = 0, ordinary = 0;  // resident bytes
  };

  Arena() = default;
  // A positive multiple of the system page size. Try whole pieces from free HugeTLB
  // pools up to explicit_bytes, then use policy for the remaining pieces.
  // When supplied, pool owns the reserved mappings and must outlive this arena.
  explicit Arena(uint64_t piece_bytes, Policy policy = Policy::thp, uint64_t explicit_bytes = 0,
                 HostPool *pool = nullptr);
  ~Arena();
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;

  // Mapping bytes for count allocations of need bytes each in an empty arena.
  // Throws invalid_argument for need outside 1..piece_bytes, overflow_error if the total cannot fit.
  static uint64_t piece_budget(uint64_t piece_bytes, uint64_t need, uint64_t count);

  // 1..piece_bytes contiguous bytes, valid until destruction. Mapping and lock failures
  // throw unless ENGINE_UNLOCKED_ARENA permits continuing after a lock failure.
  uint8_t *allocate(uint64_t need);
  // Start a new piece at an existing anonymous address; run the action to take over its lifetime.
  std::function<void()> borrow(Arena &from, uint32_t index);
  // After filling, before binding: attempt collapse and report resident backing.
  void settle();
  uint64_t remaining() const { return pieces_.empty() ? 0 : bytes_ - pieces_.back().used; }
  const std::vector<Piece> &pieces() const { return pieces_; }
  Backing backing() const;  // live /proc/self/smaps snapshot; unknown if attribution is ambiguous

 private:
  Piece new_piece();
  std::vector<Piece> pieces_;
  HostPool *pool_ = nullptr;
  uint64_t bytes_ = 1ull << 30;
  Policy policy_ = Policy::thp;
  uint64_t explicit_left_ = 0;
  std::optional<uint64_t> thp_left_;
  int lock_errno_ = 0;
};

}  // namespace engine::cpu
