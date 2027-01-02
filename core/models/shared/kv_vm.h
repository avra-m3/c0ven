// Shared 2 MiB Level Zero VM block accounting and background remapper for KV-pool / expert-cache sharing
// (ADR-0045, ADR-0048, ADR-0107). Model-agnostic: any model with Level Zero VM regions can use it or eject.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace engine::shared {

inline uint64_t vm_cdiv(uint64_t x, uint64_t a) { return (x + a - 1) / a; }

template <class BlockHandle>
struct VmRegion {
  uint8_t *va = nullptr;
  uint64_t fixed = 0;  // bytes backed for the model's lifetime
  std::vector<BlockHandle> blocks;
};

template <class BlockHandle>
struct VmOp {
  void *va = nullptr;
  BlockHandle block{};  // null/empty unmaps; non-null maps
};

// Pages backed by a region with `fixed` bytes plus `blocks` dynamic blocks of size `blk`.
inline uint32_t vm_region_pages(uint64_t fixed, uint64_t blk, uint64_t unit, uint32_t div, uint32_t cap,
                                size_t blocks) {
  const uint64_t bytes = fixed + (uint64_t)blocks * blk;
  return (uint32_t)std::min<uint64_t>(cap, bytes / unit * div);
}

// Dynamic blocks needed past `fixed` to back `pages` pages.
inline size_t vm_region_blocks(uint64_t fixed, uint64_t blk, uint64_t unit, uint32_t div, uint32_t pages) {
  const uint64_t bytes = vm_cdiv(pages, div) * unit;
  return bytes > fixed ? (size_t)vm_cdiv(bytes - fixed, blk) : 0;
}

// Cache slots held by `fixed` bytes plus `blocks` dynamic blocks of size `blk`.
inline uint32_t vm_cache_slots(uint64_t fixed, uint64_t blk, uint64_t slot_bytes, uint32_t max_experts,
                               size_t blocks) {
  return (uint32_t)std::min<uint64_t>(max_experts, (fixed + (uint64_t)blocks * blk) / slot_bytes);
}

// Dynamic blocks needed past `fixed` to hold `slots` cache entries of `slot_bytes` each.
inline size_t vm_cache_blocks_for(uint64_t fixed, uint64_t blk, uint64_t slot_bytes, uint32_t slots) {
  return vm_region_blocks(fixed, blk, slot_bytes, 1, slots);
}

// Grow or shrink `r.blocks` to `target_blocks` by moving handles to/from `spare`, queuing map/unmap ops in `ops`.
// Strong guarantee: validates spare capacity and reserves destination storage before mutating any vector.
// Returns true if any block moved.
template <class BlockHandle>
bool vm_resize_region(VmRegion<BlockHandle> &r, std::vector<BlockHandle> &spare, uint64_t blk, size_t target_blocks,
                      std::vector<VmOp<BlockHandle>> &ops, const char *err_ctx = "vm_resize_region") {
  const size_t have = r.blocks.size();
  if (have == target_blocks) return false;
  if (have < target_blocks) {
    const size_t need = target_blocks - have;
    if (spare.size() < need) throw std::logic_error(std::string(err_ctx) + ": no spare block");
    r.blocks.reserve(target_blocks);
    ops.reserve(ops.size() + need);
    for (size_t i = 0; i < need; i++) {
      const BlockHandle h = spare.back();
      spare.pop_back();
      r.blocks.push_back(h);
      ops.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk, h});
    }
    return true;
  }
  const size_t drop = have - target_blocks;
  spare.reserve(spare.size() + drop);
  ops.reserve(ops.size() + drop);
  for (size_t i = 0; i < drop; i++) {
    ops.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk, BlockHandle{}});
    spare.push_back(r.blocks.back());
    r.blocks.pop_back();
  }
  return true;
}

// Runs queued map/unmap operations synchronously or on a background thread beside inference steps (ADR-0048).
// On any synchronous or asynchronous failure, target counts are NOT published and the remapper is marked failed
// until reset() is called after rebuilding all mappings.
template <class BlockHandle>
class VmRemapper {
 public:
  using ApplyFn = std::function<void(const VmOp<BlockHandle> &)>;

  ~VmRemapper() { join_for_teardown(); }

  void queue(const VmOp<BlockHandle> &op) { ops_.push_back(op); }
  void queue(std::span<const VmOp<BlockHandle>> ops) { ops_.insert(ops_.end(), ops.begin(), ops.end()); }
  bool empty() const { return ops_.empty(); }
  bool failed() const { return failed_; }
  uint32_t kv_mapped() const { return kv_mapped_; }
  uint32_t ring_mapped() const { return ring_mapped_; }

  // Clear failure state and pending ops after a full rebuild (for example, initial load or wake).
  void reset(uint32_t kv = 0, uint32_t ring = 0) {
    join_for_teardown();
    ops_.clear();
    err_ = nullptr;
    failed_ = false;
    kv_mapped_ = kv;
    ring_mapped_ = ring;
    remap_to_ = kv;
    ring_remap_to_ = ring;
    done_.store(true, std::memory_order_release);
  }

  // Execute queued ops in order. Shrinking levels take effect immediately; growing levels take effect only after
  // the entire batch succeeds.
  void run(uint32_t kv_own, uint32_t ring_own, bool beside, ApplyFn apply,
           const std::function<void(size_t, double)> &on_bg_done = {}) {
    finish();
    if (failed_) throw std::runtime_error("moving the KV split's blocks: remapper failed and requires reset");
    kv_mapped_ = std::min(kv_mapped_, kv_own);
    ring_mapped_ = std::min(ring_mapped_, ring_own);
    if (ops_.empty()) {
      kv_mapped_ = kv_own;
      ring_mapped_ = ring_own;
      return;
    }
    std::vector<VmOp<BlockHandle>> batch = std::move(ops_);
    ops_.clear();
    if (!beside) {
      try {
        for (const auto &op : batch) apply(op);
      } catch (...) {
        failed_ = true;
        throw;
      }
      kv_mapped_ = kv_own;
      ring_mapped_ = ring_own;
      return;
    }
    remap_to_ = kv_own;
    ring_remap_to_ = ring_own;
    done_.store(false, std::memory_order_release);
    bg_ = std::thread([this, apply = std::move(apply), on_bg_done, batch = std::move(batch)] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        for (const auto &op : batch) apply(op);
        if (on_bg_done) {
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          on_bg_done(batch.size(), ms);
        }
      } catch (...) {
        err_ = std::current_exception();
      }
      done_.store(true, std::memory_order_release);
    });
  }

  void finish() {
    if (!bg_.joinable()) {
      if (failed_) throw std::runtime_error("moving the KV split's blocks: remapper failed and requires reset");
      return;
    }
    bg_.join();
    if (err_) {
      failed_ = true;
      std::exception_ptr ex = std::move(err_);
      err_ = nullptr;
      try {
        std::rethrow_exception(ex);
      } catch (const std::exception &e) {
        throw std::runtime_error(std::string("moving the KV split's blocks: ") + e.what());
      } catch (...) {
        throw std::runtime_error("moving the KV split's blocks: unknown error");
      }
    }
    kv_mapped_ = remap_to_;
    ring_mapped_ = ring_remap_to_;
  }

  void reap() {
    if (bg_.joinable() && done_.load(std::memory_order_acquire)) finish();
  }

  // Destructor-only wait: does not publish counts or rethrow errors.
  void join_for_teardown() noexcept {
    if (bg_.joinable()) bg_.join();
  }

 private:
  std::vector<VmOp<BlockHandle>> ops_;
  uint32_t kv_mapped_ = 0, ring_mapped_ = 0;
  uint32_t remap_to_ = 0, ring_remap_to_ = 0;
  std::thread bg_;
  std::atomic<bool> done_{true};
  std::exception_ptr err_;
  bool failed_ = false;
};

template <class BlockHandle>
bool vm_resize_region(VmRegion<BlockHandle> &r, std::vector<BlockHandle> &spare, uint64_t blk, size_t target_blocks,
                      VmRemapper<BlockHandle> &remapper, const char *err_ctx = "vm_resize_region") {
  std::vector<VmOp<BlockHandle>> staged;
  const bool moved = vm_resize_region(r, spare, blk, target_blocks, staged, err_ctx);
  if (moved) remapper.queue(staged);
  return moved;
}

}  // namespace engine::shared
