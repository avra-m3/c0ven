// Shared 2 MiB Level Zero VM block accounting and background remapper for KV-pool / expert-cache sharing
// (ADR-0045, ADR-0048, ADR-0107). Model-agnostic: any model with Level Zero VM regions can use it or eject.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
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

// Grow or shrink `r.blocks` to `target_blocks` by moving handles to/from `spare`, queuing map/unmap ops in `ops`.
// Returns true if any block moved.
template <class BlockHandle>
bool vm_resize_region(VmRegion<BlockHandle> &r, std::vector<BlockHandle> &spare, uint64_t blk, size_t target_blocks,
                      std::vector<VmOp<BlockHandle>> &ops, const char *err_ctx = "vm_resize_region") {
  bool moved = false;
  while (r.blocks.size() < target_blocks) {
    if (spare.empty()) throw std::logic_error(std::string(err_ctx) + ": no spare block");
    r.blocks.push_back(spare.back());
    spare.pop_back();
    ops.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk, r.blocks.back()});
    moved = true;
  }
  while (r.blocks.size() > target_blocks) {
    ops.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk, BlockHandle{}});
    spare.push_back(r.blocks.back());
    r.blocks.pop_back();
    moved = true;
  }
  return moved;
}

// Runs queued map/unmap operations synchronously or on a background thread beside inference steps (ADR-0048).
template <class BlockHandle>
class VmRemapper {
 public:
  using ApplyFn = std::function<void(const VmOp<BlockHandle> &)>;

  ~VmRemapper() {
    if (bg_.joinable()) bg_.join();
  }

  std::vector<VmOp<BlockHandle>> &ops() { return ops_; }
  bool empty() const { return ops_.empty(); }
  uint32_t kv_mapped() const { return kv_mapped_; }
  uint32_t ring_mapped() const { return ring_mapped_; }
  void set_mapped(uint32_t kv, uint32_t ring) {
    kv_mapped_ = kv;
    ring_mapped_ = ring;
  }

  // Execute queued ops in order. Shrinking levels take effect immediately; growing levels take effect once applied.
  void run(uint32_t kv_own, uint32_t ring_own, bool beside, ApplyFn apply,
           const std::function<void(size_t, double)> &on_bg_done = {}) {
    finish();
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
      for (const auto &op : batch) apply(op);
      kv_mapped_ = kv_own;
      ring_mapped_ = ring_own;
      return;
    }
    remap_to_ = kv_own;
    ring_remap_to_ = ring_own;
    done_ = false;
    bg_ = std::thread([this, apply = std::move(apply), on_bg_done, batch = std::move(batch)] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        for (const auto &op : batch) apply(op);
        if (on_bg_done) {
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          on_bg_done(batch.size(), ms);
        }
      } catch (const std::exception &ex) {
        err_ = ex.what();
      }
      done_ = true;
    });
  }

  void finish() {
    if (!bg_.joinable()) return;
    bg_.join();
    kv_mapped_ = remap_to_;
    ring_mapped_ = ring_remap_to_;
    if (!err_.empty()) {
      std::string e = std::move(err_);
      err_.clear();
      throw std::runtime_error("moving the KV split's blocks: " + e);
    }
  }

  void reap() {
    if (bg_.joinable() && done_) finish();
  }

  void join() {
    if (bg_.joinable()) bg_.join();
  }

 private:
  std::vector<VmOp<BlockHandle>> ops_;
  uint32_t kv_mapped_ = 0, ring_mapped_ = 0;
  uint32_t remap_to_ = 0, ring_remap_to_ = 0;
  std::thread bg_;
  std::atomic<bool> done_{true};
  std::string err_;
};

}  // namespace engine::shared
