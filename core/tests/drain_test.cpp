// Exercise the real overlap ledger and transfer paths with distinct contexts and destructive unmaps.
#include <array>
#include <cstring>
#include <string>

#include "models/shared/drain.h"
#include "test_util.h"

namespace {
bool peer = false;
uint8_t identity[256];
}

namespace engine::ze {

Runtime::Runtime(uint32_t, std::function<uint32_t(uint32_t)>, const std::vector<std::string> &pci)
    : ctx_(reinterpret_cast<ze_context_handle_t>(this)), cards_(pci.size()), device_bytes_(pci.size()) {
  for (size_t i = 0; i < cards_.size(); ++i) {
    auto &c = cards_[i];
    c.pci = pci[i];
    c.device = reinterpret_cast<ze_device_handle_t>(&identity[uint8_t(c.pci.front())]);
  }
}

Runtime::~Runtime() {
  for (auto &[p, info] : allocs_) delete[] static_cast<uint8_t *>(p);
  for (auto &[p, info] : ranges_) delete[] static_cast<uint8_t *>(p);
}

void *Runtime::alloc_usm(uint32_t c, size_t bytes, size_t) {
  if (budget_) budget_->device(*this, c, bytes);
  auto *p = new uint8_t[bytes];
  allocs_[p] = {int(c), bytes};
  device_bytes_[c] += bytes;
  return p;
}

void Runtime::free(void *p) {
  const auto [c, bytes] = allocs_.at(p);
  allocs_.erase(p);
  device_bytes_[c] -= bytes;
  delete[] static_cast<uint8_t *>(p);
}

void *Runtime::vm_reserve(uint32_t c, size_t bytes) {
  if (budget_) budget_->device(*this, c, bytes);
  auto *p = new uint8_t[bytes];
  ranges_[p] = {int(c), bytes};
  device_bytes_[c] += bytes;
  return p;
}

std::vector<Runtime::Extent> Runtime::extents(void *p, size_t bytes) const {
  const auto [c, n] = ranges_.at(p);
  EXPECT(bytes == n, "wrong backing size");
  return {{static_cast<uint8_t *>(p), uint32_t(c), n, nullptr}};
}

void Runtime::retire(const Extent &part) {
  EXPECT(device_bytes_[part.dev] >= part.bytes, "double retirement");
  device_bytes_[part.dev] -= part.bytes;
  if (part.va) std::memset(part.va, 0xad, part.bytes);
}

void Runtime::restore(Extent &part) {
  device_bytes_[part.dev] += part.bytes;
  part.handle = reinterpret_cast<ze_physical_mem_handle_t>(&identity[1]);
}

List::List(Runtime &rt, uint32_t c, Kind k, bool, bool order)
    : rt_(rt), card_(c), ordinal_(0), kind_(k), in_order_(order) {}
List::~List() = default;
void List::synchronize() {}
bool List::can_send(const List &other) const { return peer && rt_.context() == other.rt_.context() && !same_device(other); }
bool List::copy_from(List &from, void *dst, const void *src, size_t bytes) {
  if (!same_device(from)) return false;
  std::memcpy(dst, src, bytes);
  return true;
}
void List::copy(void *dst, const void *src, size_t bytes, ze_event_handle_t, std::initializer_list<ze_event_handle_t>) {
  std::memcpy(dst, src, bytes);
}
void List::copy_rows(void *dst, size_t dp, const void *src, size_t sp, size_t width, size_t rows) {
  for (size_t i = 0; i < rows; ++i)
    std::memcpy(static_cast<uint8_t *>(dst) + i * dp, static_cast<const uint8_t *>(src) + i * sp, width);
}

}  // namespace engine::ze

namespace {
using namespace engine;
using namespace engine::shared;
constexpr size_t bytes = 64;

void links(bool in_source, bool enabled) {
  peer = enabled;
  ze::Runtime old(1, {}, {"A", "B"}), next(1, {}, {"B", "A"});
  Transfer t;
  ze::List a(old, 0, ze::List::immediate), b(next, 0, ze::List::immediate);
  ze::List ab(old, 1, ze::List::immediate), ba(next, 1, ze::List::immediate);
  auto *input = static_cast<uint8_t *>(old.vm_reserve(0, bytes));
  auto *output = static_cast<uint8_t *>(next.vm_reserve(0, bytes));
  for (size_t i = 0; i < bytes; ++i) input[i] = uint8_t(i);
  if (in_source) {
    t.exchange(ab, old.alloc_usm(1, bytes));
  } else {
    t.exchange(ba, next.alloc_usm(1, bytes));
    t.exchange(b, next.alloc_usm(0, bytes));
  }
  t.copy({&b, output}, {&a, input}, bytes);
  EXPECT(!std::memcmp(input, output, bytes), "cross-context transfer");
  EXPECT(t.peer_bytes() == (enabled ? bytes : 0) && t.bounced_bytes() == (enabled ? 0 : bytes), "wrong transfer path");
  // The two contexts enumerate the cards in opposite order. A rank number does not establish locality.
  t.copy({&ba, next.vm_reserve(1, bytes)}, {&a, input}, bytes);
  EXPECT(t.direct_bytes() == bytes + t.peer_bytes(), "missed same-device copy");
  try {
    t.exchange(ab, input);
    EXPECT(false, "offered a virtual region as peer USM");
  } catch (const std::logic_error &) {
  }
}

void spare() {
  ze::Runtime old(1, {}, {"A"});
  Drain d(Transfer::staging);
  auto &up = d.reader(old, 0);
  auto block = reinterpret_cast<Drain::Block>(old.vm_reserve(0, bytes));
  const auto original = block;
  d.spare(old, 0, block, bytes);
  d.source(old, 0, up, bytes);
  {
    ze::Runtime next(1, {}, {"A"});
    d.track(next, 0, bytes, 0);
    next.alloc_usm(0, bytes);
    EXPECT(old.device_bytes(0) == 0, "held unused backing during a drain");
    d.reverse();
  }
  d.restore();
  EXPECT(block != original && old.device_bytes(0) == bytes, "stale spare handle after rollback");
}

void shrink() {
  ze::Runtime old(1, {}, {"A"});
  Drain d(Transfer::staging);
  auto &up = d.reader(old, 0);
  old.alloc_usm(0, bytes);
  d.source(old, 0, up, 4 * bytes);
  ze::Runtime next(1, {}, {"A"});
  d.track(next, 0, 2 * bytes, bytes);
  next.alloc_usm(0, bytes);
  try {
    next.alloc_usm(0, 1);
    EXPECT(false, "consumed the replacement's reserve under the old ceiling");
  } catch (const std::invalid_argument &) {
    EXPECT(d.device_peak("A") == 2 * bytes, "charged a rejected allocation");
  }
}

// A gives its prefix to B and takes a suffix. On rollback A's free suffix pages
// can back the prefix even though its replacements belong to a different device.
void regroup() {
  constexpr size_t limit = 2 * bytes;
  ze::Runtime old(1, {}, {"A"}), next(1, {}, {"B", "A"});
  Drain d(Transfer::staging + bytes);
  auto &up = d.reader(old, 0);
  auto &to = d.reader(next, 0);
  std::array<Drain::Bank, 2> in{};
  std::array<Drain::Bank, 4> out{};
  d.source(old, 0, up, limit);
  for (unsigned i = 0; i < in.size(); ++i) {
    in[i] = {static_cast<uint8_t *>(old.vm_reserve(0, bytes)), bytes, {}};
    std::memset(in[i].va, i + 1, bytes);
    d.range(old, 0, up, in[i], bytes, i);
  }
  for (unsigned c = 0; c < 2; ++c) d.track(next, c, limit, 0);
  try {
    for (unsigned i = 0; i < out.size(); ++i) {
      const unsigned c = i / 2;
      out[i] = {static_cast<uint8_t *>(next.vm_reserve(c, bytes)), bytes, {}};
      d.replacement(i, next, c, out[i], bytes);
      if (!c) d.transfer.copy({&to, out[i].va}, {&up, in[i].va}, bytes);
      d.moved(i, [&, i] {
        EXPECT(i < in.size(), "invented a suffix undo");
        d.transfer.copy(d.restore_to({&up, in[i].va}), {&to, out[i].va}, bytes);
      }, [&, i] { Drain::drop(next, out[i], bytes); });
    }
  } catch (const std::invalid_argument &ex) {
    EXPECT(false, "one frame should suffice for regroup: %s", ex.what());
  }
  EXPECT(old.device_bytes(0) == 0, "prefix still mapped");
  d.reverse();
  EXPECT(old.device_bytes(0) == limit, "did not reuse the released suffix");
  d.restore();
  for (unsigned i = 0; i < in.size(); ++i)
    for (unsigned j = 0; j < bytes; ++j) EXPECT(in[i].va[j] == i + 1, "lost prefix data");
}

void rollback(bool tight) {
  constexpr size_t limit = 3 * bytes;
  ze::Runtime old(1, {}, {"A"});
  Drain d(Transfer::staging + (tight ? 1 : 2) * bytes);
  auto &up = d.reader(old, 0);
  auto *scratch = old.alloc_usm(0, bytes);
  std::array<Drain::Bank, 2> in{};
  for (unsigned i = 0; i < in.size(); ++i) {
    in[i] = {static_cast<uint8_t *>(old.vm_reserve(0, bytes)), bytes, {}};
    std::memset(in[i].va, 10 + i, bytes);
  }
  d.source(old, 0, up, limit);
  d.transfer.exchange(up, scratch);
  d.scratch(old, [&] { old.free(scratch); scratch = nullptr; }, [&] {
    EXPECT(old.device_bytes(0) == 2 * bytes, "rebound before restoring weights");
    scratch = old.alloc_usm(0, bytes);
  });
  for (unsigned i = 0; i < in.size(); ++i) d.range(old, 0, up, in[i], bytes, i);
  unsigned inverses = 0, moved = 0;
  {
    ze::Runtime next(1, {}, {"A"});
    ze::List to(next, 0, ze::List::immediate);
    d.track(next, 0, limit, 0);
    std::array<Drain::Bank, 2> out{};
    try {
      next.alloc_usm(0, bytes);
      EXPECT(!scratch, "scratch retained under pressure");
      for (unsigned i = 0; i < out.size(); ++i) {
        out[i] = {static_cast<uint8_t *>(next.vm_reserve(0, bytes)), bytes, {}};
        d.replacement(i, next, 0, out[i], bytes);
        d.transfer.copy({&to, out[i].va}, {&up, in[i].va}, bytes);
        EXPECT(out[i].va[0] == 10 + i, "read from a retired address");
        d.moved(i, [&, i] {
          ++inverses;
          d.transfer.copy(d.restore_to({&up, in[i].va}), {&to, out[i].va}, bytes);
        }, [&, i] { Drain::drop(next, out[i], bytes); });
        ++moved;
      }
      next.alloc_usm(0, 1);
      EXPECT(false, "exceeded the device limit");
    } catch (const std::invalid_argument &) {
      d.reverse();
    }
  }
  d.restore();
  EXPECT(moved == (tight ? 1u : 2u) && inverses == moved, "wrong reverse frontier");
  EXPECT(scratch && old.device_bytes(0) == limit && d.device_peak("A") == limit, "wrong peak or recovery");
  for (unsigned i = 0; i < in.size(); ++i)
    for (size_t j = 0; j < bytes; ++j)
      EXPECT(in[i].va[j] == 10 + i, "failed to reconstruct bank %u", i);
}
}  // namespace

int main() {
  links(true, true);
  links(false, true);
  links(false, false);
  spare();
  shrink();
  regroup();
  rollback(false);
  rollback(true);
}
