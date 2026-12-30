// One bank's disk misses. Consumers borrow planes through the CPU job or staging copy.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "load/backing.h"

namespace engine::shared {

class MissLeases {
 public:
  // The backing outlives the owner. A host-only bank can pass null. Limit counts staging slots.
  explicit MissLeases(DiskBacking *backing, size_t limit = SIZE_MAX)
      : backing_(backing), slots_(backing ? std::min(limit, backing->capacity()) : 0) {}
  MissLeases(const MissLeases &) = delete;
  MissLeases &operator=(const MissLeases &) = delete;
  MissLeases(MissLeases &&other) noexcept
      : backing_(other.backing_),
        slots_(other.slots_),
        held_(std::move(other.held_)),
        batch_(std::exchange(other.batch_, 0)),
        ids_(std::exchange(other.ids_, {})),
        next_(std::move(other.next_)) {}
  MissLeases &operator=(MissLeases &&other) noexcept {
    if (this == &other) return *this;
    retire();
    backing_ = other.backing_;
    slots_ = other.slots_;
    held_ = std::move(other.held_);
    batch_ = std::exchange(other.batch_, 0);
    ids_ = std::exchange(other.ids_, {});
    next_ = std::move(other.next_);
    return *this;
  }

  struct Request {
    uint32_t id;
    size_t index;
  };

  // Resolve a whole bank before binding any row. The ring must fit all distinct IDs.
  // Rows with the same ID share a lease until retire(), independent of physical completion order.
  void gather(std::span<const Request> rows, auto parts, auto bind) {
    if (rows.empty()) return;
    if (!slots_ || batch_ || !held_.empty()) throw std::logic_error("expert bank unavailable");
    std::map<uint32_t, size_t> slot;
    std::vector<uint32_t> ids;
    for (auto row : rows)
      if (slot.try_emplace(row.id, ids.size()).second) ids.push_back(row.id);
    if (ids.size() > slots_) throw std::invalid_argument("expert bank exceeds staging slots");
    auto batch = read(ids, parts).get();
    for (auto [id, index] : rows) bind(index, std::as_const(batch.leases[slot.at(id)]));
    held_ = std::move(batch.leases);
  }

  // Start the first read before activations arrive. Borrow the grouped, distinct IDs in
  // read order through consume() or cancellation. Output row order belongs to the caller.
  void prefetch(std::span<const uint32_t> ids, auto parts) {
    if (batch_ || !held_.empty()) throw std::logic_error("expert leases already in use");
    if (ids.empty()) return;
    if (!slots_) throw std::logic_error("missing expert backing");
    batch_ = ids.size() <= slots_ ? slots_ : std::max<size_t>(1, slots_ / 2);
    ids_ = ids;
    try {
      issue(parts);
    } catch (...) {
      retire();
      throw;
    }
  }

  // The consumer joins every reader of this batch's planes before returning. With a
  // single slot, drop the last lease before scheduling another physical read.
  void consume(auto parts, auto use) {
    using Clock = std::chrono::steady_clock;
    try {
      while (!ids_.empty()) {
        const bool pending = !next_.ready();
        const auto start = Clock::now();
        auto batch = next_.get();
        const double wait = pending ? std::chrono::duration<double>(Clock::now() - start).count() : 0;
        const auto ids = ids_.first(batch.leases.size());
        ids_ = ids_.subspan(ids.size());
        const bool overlap = slots_ > 1;
        if (overlap && !ids_.empty()) issue(parts);
        use(ids, std::as_const(batch), wait);
        if (!overlap && !ids_.empty()) {
          batch.leases.clear();
          issue(parts);
        }
      }
      batch_ = 0;
    } catch (...) {
      retire();
      throw;
    }
  }

  // Cancel or finish a bank. Discarding a Completion joins even a failed read.
  void retire() noexcept {
    held_.clear();
    if (next_.valid()) next_ = {};
    ids_ = {};
    batch_ = 0;
  }

 private:
  void issue(auto &parts) { next_ = read(ids_.first(std::min(batch_, ids_.size())), parts); }

  Completion<DiskBacking::Batch> read(std::span<const uint32_t> ids, auto &parts) {
    std::vector<std::vector<DiskSpan>> requests;
    requests.reserve(ids.size());
    for (uint32_t id : ids) {
      const auto spans = parts(id);
      requests.emplace_back(spans.begin(), spans.end());
    }
    return backing_->prefetch(std::move(requests));
  }

  DiskBacking *backing_;
  size_t slots_;
  std::vector<DiskBacking::Lease> held_;
  size_t batch_ = 0;
  std::span<const uint32_t> ids_;
  Completion<DiskBacking::Batch> next_;
};

}  // namespace engine::shared
