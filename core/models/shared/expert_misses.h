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
  // The backing outlives the owner. A host-only bank can pass null.
  explicit MissLeases(DiskBacking *backing) : backing_(backing) {}

  // Borrow once per ID until retire(). Resolve the spans only on the first miss.
  const DiskBacking::Lease &acquire(uint32_t id, auto parts) {
    if (!backing_ || batch_) throw std::logic_error("expert read outside a synchronous bank");
    auto [it, fresh] = held_.try_emplace(id);
    if (fresh) {
      try {
        it->second = backing_->acquire(parts(id));
      } catch (...) {
        held_.erase(it);
        throw;
      }
    }
    return it->second;
  }

  struct Request {
    uint32_t id;
    size_t index;
  };

  // Resolve a whole bank before binding any row. The ring must fit all distinct IDs.
  // Rows with the same ID share a lease until retire(), independent of physical completion order.
  void gather(std::span<const Request> rows, auto parts, auto bind) {
    if (rows.empty()) return;
    if (!backing_ || batch_ || !held_.empty()) throw std::logic_error("expert bank unavailable");
    try {
      std::vector<uint32_t> ids;
      for (auto row : rows)
        if (held_.try_emplace(row.id).second) ids.push_back(row.id);
      auto batch = read(ids, parts).get();
      for (size_t i = 0; i < ids.size(); ++i) held_.at(ids[i]) = std::move(batch.leases[i]);
      for (auto [id, index] : rows) bind(index, std::as_const(held_.at(id)));
    } catch (...) {
      retire();
      throw;
    }
  }

  // Start the first read before activations arrive. Borrow the grouped, distinct IDs in
  // read order through consume() or cancellation. Output row order belongs to the caller.
  void prefetch(std::span<const uint32_t> ids, auto parts) {
    if (batch_ || !held_.empty()) throw std::logic_error("expert leases already in use");
    if (ids.empty()) return;
    if (!backing_) throw std::logic_error("missing expert backing");
    const size_t slots = backing_->capacity();
    batch_ = ids.size() <= slots ? slots : std::max<size_t>(1, slots / 2);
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
        const bool overlap = backing_->capacity() > 1;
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
  std::map<uint32_t, DiskBacking::Lease> held_;
  size_t batch_ = 0;
  std::span<const uint32_t> ids_;
  Completion<DiskBacking::Batch> next_;
};

}  // namespace engine::shared
