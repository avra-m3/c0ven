// Bounded staging for one expert per slot. Each part can come from a different file.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "util/serial.h"

namespace engine {

class DirectReader;

// Foreground reads never queue behind background work. An admitted read can finish.
class ReadPriority {
 public:
  void foreground(auto read) {
    struct Release {
      std::atomic<unsigned> &active;
      ~Release() {
        if (--active == 0) active.notify_all();
      }
    } release{active_};
    ++active_;
    read();
  }

  void wait() const {
    while (const unsigned n = active_.load()) active_.wait(n);
  }

 private:
  std::atomic<unsigned> active_{0};
};

struct DiskSpan {
  uint32_t shard;  // file index in DirectReader
  uint64_t offset, bytes;  // absolute byte offset and length within that file

  bool operator==(const DiskSpan &) const = default;
};

class DiskBacking {
  struct Slot;

 public:
  // Optional in-place conversion of one part, on the reading thread, before any lease is published.
  using Unpack = void (*)(std::span<uint8_t>);

  enum class Reuse { none, immutable };

  // Borrows reader through the last acquire. Allocates slots buffers of slot_bytes each.
  // Throws on zero sizes, a budget not divisible by 4096, overflow or allocation failure.
  // Immutable permits prefetch to reuse unpacked bytes while all files and the conversion stay fixed.
  DiskBacking(DirectReader &reader, size_t slots, uint64_t slot_bytes, Unpack unpack = nullptr,
              Reuse reuse = Reuse::none);
  DiskBacking(const DiskBacking &) = delete;
  DiskBacking &operator=(const DiskBacking &) = delete;

  // Keep a copy or move the lease to the completion worker until all consumers finish.
  // The last copy releases the slot. Leases can outlive both the backing and the reader.
  class Lease {
   public:
    // Unpacked bytes of the zero-based input span, borrowed until the last lease goes away.
    // Throws std::out_of_range for an invalid index or an empty lease.
    std::span<const uint8_t> part(size_t index) const;

   private:
    friend class DiskBacking;
    std::shared_ptr<Slot> slot_;
  };

  // Concurrent calls read independently. Each nonempty span consumes its own DirectReader::span
  // bytes. Throws on empty input, overflow, excess size or read failure. If all slots are in use,
  // throws std::runtime_error without waiting.
  // When supplied, priority gates each span separately, never foreground prefetch.
  Lease acquire(std::span<const DiskSpan> spans, const ReadPriority *priority = nullptr);
  size_t capacity() const { return slots_.size(); }

  // Per-stream slot budget for overlapping disk reads with staging. All concurrent
  // streams must use the same count. Throws if there is not even one slot per stream.
  size_t stream_slots(size_t streams, size_t spans = 1) const;

  struct Batch {
    std::vector<Lease> leases;
    uint64_t bytes;  // aligned spans actually read by this batch
    double seconds;  // worker time for this batch, excluding queue wait and consumer wait
    std::chrono::steady_clock::time_point begin, end;
  };
  // Issue one batch in input order. Concurrent submissions to this backing share its worker.
  // Until all results are collected or discarded, keep the backing and reader alive and give
  // this worker exclusive use of the reader's pool.
  Completion<Batch> prefetch(std::vector<std::vector<DiskSpan>> requests);

 private:
  std::span<const uint8_t> read(const DiskSpan &span, uint8_t *dst);
  Lease reserve(std::span<const DiskSpan> spans);
  struct Entry {
    std::shared_ptr<Slot> slot;
    std::weak_ptr<Slot> live;
    uint64_t used;
  };
  Lease borrow(Entry &entry);
  Lease find(const std::vector<DiskSpan> &spans);

  DirectReader &reader_;
  const uint64_t slot_bytes_;
  const Unpack unpack_;
  std::vector<Entry> slots_;
  const Reuse reuse_;
  uint64_t clock_ = 0;
  std::mutex claim_;
  SerialWorker<Batch> worker_;
};

}  // namespace engine
