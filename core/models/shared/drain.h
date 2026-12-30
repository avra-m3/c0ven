// Transaction-local accounting for resources that coexist only at a committed boundary.
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "models/shared/kv_vm.h"
#include "models/shared/reshard.h"
#include "ze/ze.h"

namespace engine::shared {

// Align the old and new piece streams, keeping reserved pages within the target budget.
// An absent source denotes a fresh allocation. Only extra_huge of those may use reserved pages.
struct Recycle {
  static constexpr uint32_t fresh = UINT32_MAX;
  std::vector<uint32_t> pieces;
  uint32_t extra_huge;
};
Recycle recycle(std::span<const uint8_t> reserved, uint32_t wanted, uint32_t huge);

// The old weights and state keep their virtual addresses. A frame yields physical pages only when
// an allocation on the same PCI device would exceed the overlap budget. Once a bank moves, its
// replacement is itself the undo record: at most the moving frontier needs a RAM image.
class Drain final : public ze::Runtime::Budget {
 public:
  using Block = ze_physical_mem_handle_t;
  using Bank = VmRegion<Block>;
  static constexpr uint32_t fixed = UINT32_MAX;
  explicit Drain(uint64_t workspace);
  Transfer transfer;
  ze::List &reader(ze::Runtime &rt, uint32_t card);
  void track(ze::Runtime &rt, uint32_t card, uint64_t limit, uint64_t reserve);
  void source(ze::Runtime &rt, uint32_t card, ze::List &up, uint64_t limit);
  void range(ze::Runtime &rt, uint32_t card, ze::List &up, Bank &region, uint64_t block,
             uint32_t id = fixed);
  void spare(ze::Runtime &rt, uint32_t card, Block &block, uint64_t bytes);
  // An exchange buffer can be bound in lists on several cards. Retire and rebuild those together.
  void scratch(ze::Runtime &rt, std::function<void()> release, std::function<void()> rebind);
  // Register the inverse only when every original cache slot now has resident backing.
  void replacement(uint32_t id, const ze::Runtime &rt, uint32_t card, const Bank &region, uint64_t block);
  void moved(uint32_t id, std::function<void()> inverse, std::function<void()> drop);
  Region restore_to(Region dest) const;
  static void drop(ze::Runtime &rt, const Bank &region, uint64_t block);
  void host(size_t bytes);
  void pin(size_t bytes) override {
    host(bytes);
    pinned_ += bytes;
  }
  size_t pinned() const { return pinned_; }
  uint64_t device_peak(const std::string &pci) const {
    auto it = cards_.find(pci);
    return it == cards_.end() ? 0 : it->second.peak;
  }

  // Arena addresses are stable, but their owners, offsets and native column order can change.
  void remember(uint32_t bank, uint8_t *address, size_t bytes);
  void protect(uint32_t writer, uint8_t *address, size_t bytes);
  uint8_t *read(uint8_t *address) const;
  void preserve(uint8_t *address);  // no inverse for a slot leaving the resident tiers
  uint8_t *recover(uint8_t *address) const;  // reconstruct this slot, or null if already safe
  void adopt(std::function<void()> action) { adoptions_.push_back(std::move(action)); }
  // On failure reverse completed moves before destroying the target, then reinstate all
  // remaining backing after the target's context and working buffers have gone.
  void reverse();
  void restore();
  void commit();
  size_t peak() const { return peak_; }

 private:
  struct Release {
    size_t bytes;
    void operator()(uint8_t *p) const;
  };
  using Image = std::unique_ptr<uint8_t[], Release>;
  Image allocate(size_t bytes);
  struct Slot {
    uint32_t bank;
    uint8_t *base;
    size_t bytes;
    Image image;
    bool moved = false, keep = false, dirty = false, rebuild = false;
    bool direct = false, owed = false;
  };
  void discard(Slot &s);
  void write_back(Slot &s);
  std::map<uintptr_t, Slot> slots_;
  std::map<uint32_t, std::vector<Slot *>> inputs_, behind_;
  std::vector<std::function<void()>> adoptions_;
  struct Frame {
    ze::Runtime *rt;
    ze::List *up;
    uint32_t id;
    std::vector<ze::Runtime::Extent> parts;
    std::span<Block> handles;
    uint8_t *base;
    uint64_t bytes, backing;  // logical bytes to recover and physical bytes returned to the card
    size_t retired = 0;
    Image data;
    bool owed = false, boundary = false;
  };
  struct Card {
    ze::Runtime *old = nullptr, *next = nullptr;
    uint32_t from = 0, to = 0;
    uint64_t previous = 0, limit = 0, reserve = 0, peak = 0;
    std::deque<Frame> frames;
    std::vector<Frame> boundaries;
    size_t head = 0;
    uint64_t ceiling() const;
    size_t used() const;
  };
  struct Scratch {
    std::function<void()> release, rebind;
  };
  std::map<ze::Runtime *, Scratch> scratch_;
  struct Undo {
    uint32_t id;
    std::function<void()> inverse, drop;
  };
  void device(ze::Runtime &rt, uint32_t card, size_t bytes) override;
  void park(Frame &frame);
  void image(Frame &frame);
  void discard(Frame &frame);
  void put_back(Frame &frame);
  std::map<std::string, Card> cards_;
  std::vector<std::unique_ptr<ze::List>> readers_;
  std::map<uint32_t, std::vector<Frame *>> banks_;
  void reserve_undo(uint64_t credit);
  std::map<uint32_t, std::vector<std::pair<std::string, uint64_t>>> backing_;
  std::map<uint32_t, std::vector<Frame *>> returns_;
  std::vector<Undo> history_;
  uint64_t workspace_, used_ = 0, peak_ = 0, pinned_ = 0, reserved_ = 0;
};

}  // namespace engine::shared
