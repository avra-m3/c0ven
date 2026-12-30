#include "backing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>

#include "direct.h"

namespace engine {

struct DiskBacking::Slot {
  explicit Slot(uint64_t bytes) : data(aligned_buffer(bytes)) {}
  AlignedBuffer data;
  std::atomic_flag busy{};
  std::vector<std::span<const uint8_t>> parts;
};

DiskBacking::DiskBacking(DirectReader &reader, size_t slots, uint64_t slot_bytes, Unpack unpack)
    : reader_(reader), slot_bytes_(slot_bytes), unpack_(unpack) {
  if (!slots || !slot_bytes || slot_bytes % DirectReader::kAlign || slots > SIZE_MAX / slot_bytes)
    throw std::runtime_error("invalid disk staging budget");
  slots_.reserve(slots);
  for (size_t i = 0; i < slots; ++i) slots_.push_back(std::make_shared<Slot>(slot_bytes));
}

std::span<const uint8_t> DiskBacking::Lease::part(size_t index) const {
  if (!slot_) throw std::out_of_range("empty disk lease");
  return slot_->parts.at(index);
}

DiskBacking::Lease DiskBacking::reserve(std::span<const DiskSpan> spans) {
  // Even one byte occupies a whole aligned block. This also bounds the part table.
  if (spans.empty() || spans.size() > slot_bytes_ / DirectReader::kAlign)
    throw std::runtime_error("invalid disk span count");
  uint64_t left = slot_bytes_;
  for (const auto &s : spans) {
    if (!s.bytes || s.offset > INT64_MAX || s.bytes > INT64_MAX - s.offset)
      throw std::runtime_error("invalid disk span");
    const auto n = DirectReader::span(s.offset, s.bytes);
    if (n > left) throw std::runtime_error("disk spans exceed staging slot");
    left -= n;
  }

  // A concurrent claim could otherwise take a free slot ahead of this scan after
  // releasing one behind it. Reads and releases do not need the lock.
  std::lock_guard lock(claim_);
  for (const auto &slot : slots_) {
    if (slot->busy.test_and_set()) continue;
    // A separate owner per acquisition releases the slot even if allocation or a read throws.
    Lease lease;
    lease.slot_ = std::shared_ptr<Slot>(slot.get(), [slot](Slot *) { slot->busy.clear(); });
    slot->parts.resize(spans.size());
    return lease;
  }
  throw std::runtime_error("no free disk staging slot");
}

std::span<const uint8_t> DiskBacking::read(const DiskSpan &s, uint8_t *dst) {
  const auto *src = reader_.read_one(s.shard, s.offset, s.bytes, dst);
  if (unpack_) unpack_({dst + (src - dst), s.bytes});
  return {src, s.bytes};
}

DiskBacking::Lease DiskBacking::acquire(std::span<const DiskSpan> spans) {
  auto lease = reserve(spans);
  auto *dst = lease.slot_->data.get();
  for (size_t i = 0; i < spans.size(); ++i) {
    const auto &s = spans[i];
    lease.slot_->parts[i] = read(s, dst);
    dst += DirectReader::span(s.offset, s.bytes);
  }
  return lease;
}

size_t DiskBacking::stream_slots(size_t streams, size_t spans) const {
  if (!streams || streams > capacity() || !spans) throw std::invalid_argument("invalid disk stream count");
  const size_t window = (size_t(reader_.pool().size()) + spans - 1) / spans;
  // Two windows let one batch occupy the readers while its predecessor uploads.
  return std::min(capacity() / streams, 2 * window);
}

Completion<DiskBacking::Batch> DiskBacking::prefetch(std::vector<std::vector<DiskSpan>> requests) {
  if (requests.empty() || requests.size() > slots_.size()) throw std::invalid_argument("invalid disk batch size");
  using Clock = std::chrono::steady_clock;
  return worker_.submit([this, batch = std::move(requests)] {
    const auto start = Clock::now();
    // A decode often needs only one expert. Let its disjoint planes use the pool
    // concurrently. Slot ownership and part storage stay fixed until all reads join.
    struct Read {
      DiskSpan span;
      uint8_t *dst;
      std::span<const uint8_t> *part;
    };
    std::vector<Lease> leases;
    std::vector<Read> reads;
    for (const auto &request : batch) {
      auto &slot = *leases.emplace_back(reserve(request)).slot_;
      auto *dst = slot.data.get();
      for (size_t i = 0; i < request.size(); ++i) {
        const auto &s = request[i];
        reads.push_back({s, dst, &slot.parts[i]});
        dst += DirectReader::span(s.offset, s.bytes);
      }
    }
    reader_.pool().run(reads.size(), [&](size_t i) {
      const auto &[s, dst, part] = reads[i];
      *part = read(s, dst);
    });
    const auto end = Clock::now();
    return Batch{std::move(leases), std::chrono::duration<double>(end - start).count(), start, end};
  });
}

}  // namespace engine
