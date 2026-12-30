#include "models/shared/drain.h"
#include "models/shared/fixed_cache.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace engine::shared {
namespace {

// Freed expert-sized allocations can leave gigabytes resident in the process heap.
// Give recovery images their own mappings; pool only sub-page records on the heap.
size_t image_bytes(size_t bytes) {
  const size_t page = getpagesize();
  if (bytes < page) return bytes;
  if (bytes > SIZE_MAX - (page - 1)) throw std::bad_alloc();
  return vm_cdiv(bytes, page) * page;
}

}  // namespace

void Drain::Release::operator()(uint8_t *p) const {
  if (bytes) munmap(p, bytes);
  else delete[] p;
}

Drain::Image Drain::allocate(size_t bytes) {
  const size_t n = image_bytes(bytes);
  host(n);
  if (n < size_t(getpagesize())) {
    if (auto *p = new (std::nothrow) uint8_t[n]) return Image(p, Release{0});
  } else {
    void *p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) return Image(static_cast<uint8_t *>(p), Release{n});
  }
  used_ -= n;
  throw std::bad_alloc();
}

Recycle recycle(std::span<const uint8_t> reserved, uint32_t wanted, uint32_t huge) {
  huge = std::min(huge, wanted);
  uint32_t ordinary = wanted - huge;
  std::vector<uint32_t> keep;
  for (uint32_t i = 0; i < reserved.size(); ++i) {
    auto &left = reserved[i] ? huge : ordinary;
    if (!left) continue;
    --left;
    keep.push_back(i);
  }
  // Interleave growth with the old pieces. Consuming the whole old arena first
  // would overwrite later banks before their weights had been read.
  Recycle plan{std::vector<uint32_t>(wanted, Recycle::fresh), huge};
  for (size_t i = 0; i < keep.size(); ++i) plan.pieces[(i + 1) * wanted / keep.size() - 1] = keep[i];
  return plan;
}

void Drain::remember(uint32_t bank, uint8_t *address, size_t bytes) {
  if (!address || !bytes) throw std::invalid_argument("missing resident expert");
  auto [it, ok] = slots_.emplace(reinterpret_cast<uintptr_t>(address), Slot{bank, address, bytes, {}});
  if (!ok) throw std::logic_error("duplicate resident slot");
  inputs_[bank].push_back(&it->second);
}

void Drain::protect(uint32_t writer, uint8_t *address, size_t bytes) {
  const auto begin = reinterpret_cast<uintptr_t>(address);
  auto it = slots_.upper_bound(begin);
  if (it != slots_.begin()) --it;
  for (; it != slots_.end() && it->first < begin + bytes; ++it) {
    auto &s = it->second;
    if (s.dirty || it->first + s.bytes <= begin) continue;
    // Banks publish in ascending order. On rollback both the reader and the
    // last overlapping output must have retired before this address is safe.
    behind_[std::min(s.bank, writer)].push_back(&s);
    if (!s.moved || s.keep) {
      s.image = allocate(s.bytes);
      std::memcpy(s.image.get(), s.base, s.bytes);
    }
    // If this input was retired before its first overwrite, all writers
    // of the address will have been undone when its inverse runs.
    s.direct = s.moved && !s.keep;
    s.dirty = true;
  }
}

uint8_t *Drain::read(uint8_t *address) const {
  const auto it = slots_.find(reinterpret_cast<uintptr_t>(address));
  if (it == slots_.end() || !it->second.dirty) return address;
  if (!it->second.image) throw std::logic_error("retired expert slot");
  return it->second.image.get();
}

void Drain::preserve(uint8_t *address) {
  slots_.at(reinterpret_cast<uintptr_t>(address)).keep = true;
}

uint8_t *Drain::recover(uint8_t *address) const {
  const auto &s = slots_.at(reinterpret_cast<uintptr_t>(address));
  return s.direct ? s.base : s.rebuild ? s.image.get() : nullptr;
}

void Drain::discard(Slot &s) {
  if (!s.image) return;
  s.image.reset();
  used_ -= image_bytes(s.bytes);
}

void Drain::write_back(Slot &s) {
  if (!s.dirty) return;
  if (!s.direct) {
    if (!s.image) throw std::logic_error("missing spill recovery data");
    std::memcpy(s.base, s.image.get(), s.bytes);
  }
  s.dirty = false;
  discard(s);
}

Drain::Drain(uint64_t workspace) : workspace_(workspace) {
  host(Transfer::staging);
}

size_t Drain::Card::used() const {
  return (old ? old->device_bytes(from) : 0) + (next ? next->device_bytes(to) : 0);
}

uint64_t Drain::Card::ceiling() const {
  const uint64_t total = std::max(limit, previous);
  return total > reserve ? total - reserve : 0;
}

ze::List &Drain::reader(ze::Runtime &rt, uint32_t card) {
  return *readers_.emplace_back(std::make_unique<ze::List>(rt, card, ze::List::immediate));
}

void Drain::source(ze::Runtime &rt, uint32_t card, ze::List &up, uint64_t limit) {
  Card &c = cards_[rt.cards().at(card).pci];
  c.old = &rt;
  c.from = card;
  c.previous = limit;
  c.peak = c.used();
  const auto b = rt.binding(card);
  if (b.backed)
    c.frames.push_back({&rt, &up, fixed, rt.extents(b.base, b.backed), {}, b.base, b.backed, b.backed, 0, {}});
}

void Drain::range(ze::Runtime &rt, uint32_t card, ze::List &up, Bank &region, uint64_t block, uint32_t id) {
  const uint64_t n = region.fixed + block * region.blocks.size();
  if (!n) return;
  const auto pages = cache_pages(rt, region, block);
  auto &c = cards_.at(rt.cards().at(card).pci);
  if (pages.tail) {
    auto *tail = pages.va + pages.bytes;
    auto &edge = c.boundaries.emplace_back(&rt, &up, fixed, rt.extents(tail, block),
                                           std::span<Block>{}, tail, block, block, 0, nullptr);
    edge.boundary = true;
  }
  if (!pages.bytes) {
    // A short bank can straddle two shared pages without owning either. Keep its
    // reads and inverse writes contiguous even after those pages have gone.
    c.frames.push_back({&rt, &up, fixed, {}, {}, region.va, n, 0, 0, {}});
    return;
  }
  auto &frame = c.frames.emplace_back(&rt, &up, id, rt.extents(pages.va, pages.bytes), region.blocks,
                                       region.va, n, pages.bytes, 0, nullptr);
  if (id != fixed) banks_[id].push_back(&frame);
}

void Drain::spare(ze::Runtime &rt, uint32_t card, Block &block, uint64_t bytes) {
  // Both backends register unused blocks before source() so we yield them before
  // parking the binding or a live KV range. This may be the first frame on a card.
  auto &c = cards_[rt.cards().at(card).pci];
  c.frames.push_back({&rt, nullptr, fixed, {{nullptr, card, bytes, block}}, {&block, 1}, nullptr, 0, bytes, 0, {}});
}

void Drain::scratch(ze::Runtime &rt, std::function<void()> release, std::function<void()> rebind) {
  scratch_[&rt] = {std::move(release), std::move(rebind)};
}

void Drain::track(ze::Runtime &rt, uint32_t card, uint64_t limit, uint64_t reserve) {
  auto &c = cards_[rt.cards().at(card).pci];
  c.next = &rt;
  c.to = card;
  c.limit = limit;
  c.reserve = reserve;
  // Retire a shared page only after every bank touching it has an image or an inverse.
  for (auto &edge : c.boundaries) c.frames.push_back(std::move(edge));
  c.boundaries.clear();
  rt.budget(this);
}

void Drain::host(size_t bytes) {
  if (bytes > workspace_ - used_ - reserved_) throw std::invalid_argument("insufficient RAM for live placement peak");
  used_ += bytes;
  peak_ = std::max(peak_, used_);
}

void Drain::device(ze::Runtime &rt, uint32_t card, size_t bytes) {
  const auto &pci = rt.cards().at(card).pci;
  Card &c = cards_.at(pci);
  // A shrinking card may use the old limit for overlap, but the replacement alone
  // must leave the driver's reserve free under its own, smaller limit.
  const uint64_t target = c.limit - std::min(c.limit, c.reserve);
  if (c.next != &rt || bytes > target || rt.device_bytes(card) > target - bytes)
    throw std::invalid_argument("device allocation exceeds target budget on " + pci);
  while (c.used() > c.ceiling() - bytes) {
    if (auto s = scratch_.find(c.old); s != scratch_.end() && s->second.release) {
      std::erase_if(transfer.exchanges_, [&](const auto &x) { return &x.owner->runtime() == c.old; });
      auto release = std::exchange(s->second.release, {});
      release();
      continue;
    }
    if (c.head == c.frames.size())
      throw std::invalid_argument("insufficient overlapping VRAM on " + pci + " (" +
                                  std::to_string(c.used() + bytes) + " bytes needed)");
    park(c.frames[c.head++]);
  }
  c.peak = std::max(c.peak, uint64_t(c.used() + bytes));
}

void Drain::image(Frame &f) {
  if (!f.bytes || f.data) return;
  f.data = allocate(f.bytes);
  // Only logical images belong in the address index. A boundary can overlap several.
  if (!f.boundary)
    transfer.parked_.emplace(reinterpret_cast<uintptr_t>(f.base), std::span(f.data.get(), f.bytes));
}

void Drain::discard(Frame &f) {
  if (!f.data) return;
  if (!f.boundary) transfer.parked_.erase(reinterpret_cast<uintptr_t>(f.base));
  f.data.reset();
  used_ -= image_bytes(f.bytes);
}

void Drain::park(Frame &f) {
  // A completed bank can be reconstructed directly from the destination on rollback.
  if (f.bytes && (f.id == fixed || !banks_.contains(f.id) ||
                  std::none_of(history_.begin(), history_.end(), [&](const Undo &u) {
                    return u.id == f.id && u.inverse;
                  }))) {
    image(f);
    Transfer{}.copy({nullptr, f.data.get()}, {f.up, f.base}, f.bytes);
  } else if (f.bytes) {
    f.owed = true;
    reserve_undo(0);
  }
  for (auto &p : f.parts) {
    f.rt->retire(p);
    ++f.retired;
  }
}

void Drain::replacement(uint32_t id, const ze::Runtime &rt, uint32_t card, const Bank &region, uint64_t block) {
  backing_[id].emplace_back(rt.cards().at(card).pci, cache_pages(rt, region, block).bytes);
}

// Dry-run the inverse before giving up a recovery image. Count only memory a completed
// destination bank will certainly yield on the same PCI device, never speculative frees.
void Drain::reserve_undo(uint64_t credit) {
  struct Returned {
    uint64_t free = 0;
    std::deque<Frame *> waiting;
  };
  std::map<std::string, Returned> cards;
  std::map<uint32_t, std::vector<Frame *>> schedule;
  uint64_t pending = 0, peak = 0;
  for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
    for (auto *f : banks_[it->id]) {
      if (!f->owed) continue;
      cards[f->rt->cards()[f->parts[0].dev].pci].waiting.push_back(f);
      pending += image_bytes(f->bytes);
    }
    for (auto *s : inputs_[it->id])
      if (s->owed) pending += image_bytes(s->bytes);
    peak = std::max(peak, pending);
    for (auto *s : behind_[it->id])
      if (s->owed) pending -= image_bytes(s->bytes);
    for (const auto &[pci, bytes] : backing_[it->id]) cards[pci].free += bytes;
    // A previously released bank can cover this frame even if its new owner changed.
    for (auto &[pci, c] : cards) {
      while (!c.waiting.empty() && c.waiting.front()->backing <= c.free) {
        auto *f = c.waiting.front();
        c.waiting.pop_front();
        c.free -= f->backing;
        pending -= image_bytes(f->bytes);
        schedule[it->id].push_back(f);
      }
    }
  }
  if (peak > workspace_ - (used_ - credit))
    throw std::invalid_argument("insufficient RAM to restore the original placement");
  returns_.swap(schedule);
  reserved_ = peak;
}

void Drain::moved(uint32_t id, std::function<void()> inverse, std::function<void()> release) {
  history_.push_back({id, std::move(inverse), std::move(release)});
  if (history_.back().inverse) {
    uint64_t credit = 0;
    for (auto *f : banks_[id])
      if ((f->owed = f->retired != 0)) credit += image_bytes(f->bytes);
    for (auto *s : inputs_[id])
      if ((s->owed = s->dirty && !s->keep)) credit += image_bytes(s->bytes);
    reserve_undo(credit);
    for (auto *f : banks_[id]) discard(*f);
    for (auto *s : inputs_[id]) {
      s->moved = true;
      if (!s->keep) discard(*s);
    }
  }
}

Region Drain::restore_to(Region dest) const {
  const auto pos = reinterpret_cast<uintptr_t>(dest.data);
  auto it = transfer.parked_.upper_bound(pos);
  if (it != transfer.parked_.begin()) {
    --it;
    const auto offset = pos - it->first;
    if (offset < it->second.size()) return {nullptr, it->second.data() + offset};
  }
  return dest;
}

void Drain::drop(ze::Runtime &rt, const Bank &region, uint64_t block) {
  const auto pages = cache_pages(rt, region, block);
  if (pages.bytes)
    for (const auto &part : rt.extents(pages.va, pages.bytes)) rt.retire(part);
}

void Drain::put_back(Frame &f) {
  if (!f.retired) return discard(f);
  const auto fixed_parts = f.parts.size() - f.handles.size();
  for (size_t i = 0; i < f.retired; ++i) {
    auto &p = f.parts[i];
    f.rt->restore(p);
    if (i >= fixed_parts) f.handles[i - fixed_parts] = p.handle;
  }
  if (f.bytes) {
    if (!f.data) throw std::logic_error("missing bank recovery data");
    // A bank's shared edges are either still intact or restored separately after
    // the target is gone. Only the interior has been credited to this inverse.
    auto *start = f.parts.front().va;
    Transfer{}.copy({f.up, start}, {nullptr, f.data.get() + (start - f.base)}, f.backing);
  }
  f.retired = 0;
  discard(f);
}

void Drain::reverse() {
  transfer.exchanges_.clear();
  reserved_ = 0;
  while (!history_.empty()) {
    auto &u = history_.back();
    bool restore = false;
    for (auto *f : banks_[u.id]) {
      if (!f->retired || f->data) continue;
      image(*f);
      restore = true;
    }
    for (auto *s : inputs_[u.id]) {
      if (!s->dirty || s->image) continue;
      if (!s->direct) {
        s->image = allocate(s->bytes);
        s->rebuild = true;
      }
      restore = true;
    }
    if (restore) u.inverse();
    if (auto it = behind_.find(u.id); it != behind_.end())
      for (auto *s : it->second) write_back(*s);
    u.drop();
    // Return each GPU its original cache as the reverse frontier passes it. Remaining
    // images wait for destruction of the destination's non-cache allocations.
    if (auto it = returns_.find(u.id); it != returns_.end())
      for (auto *f : it->second) put_back(*f);
    history_.pop_back();
  }
}

void Drain::restore() {
  for (auto &[address, s] : slots_) write_back(s);
  // All original addresses and host views must be usable before recording peer lists.
  for (auto &[pci, c] : cards_)
    for (auto &f : c.frames) put_back(f);
  for (auto &[rt, s] : scratch_)
    if (!s.release && s.rebind) s.rebind();
  // The caller checks retirement before this Drain goes out of scope.
  // Only now are the temporary source lists no longer needed for rollback.
  readers_.clear();
}

void Drain::commit() {
  transfer.exchanges_.clear();
  for (auto &action : adoptions_) action();
  for (auto &[pci, c] : cards_) {
    if (c.next) c.next->budget(nullptr);
    std::fprintf(stderr, "engine: placement %s peak device %llu B\n", pci.c_str(), (unsigned long long)c.peak);
  }
  std::fprintf(stderr, "engine: placement peak additional host %llu B\n", (unsigned long long)peak_);
  std::fprintf(stderr, "engine: placement peer writes %llu B\n", (unsigned long long)transfer.peer_bytes());
  history_.clear();
  readers_.clear();
}

}  // namespace engine::shared
