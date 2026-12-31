// Exercise the real overlap ledger and transfer paths with distinct contexts and destructive unmaps.
#include <unistd.h>

#include <array>
#include <cstring>
#include <string>

#include "models/shared/dflash_migration.h"
#include "models/shared/drain.h"
#include "models/shared/fixed_cache.h"
#include "test_util.h"

namespace {
bool peer = false;
unsigned live_lists = 0;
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
  auto *p = new uint8_t[bytes];
  ranges_[p] = {int(c), bytes};
  return p;
}

ze_physical_mem_handle_t Runtime::vm_create(uint32_t c, size_t bytes) {
  static uintptr_t id = 0;
  if (budget_) budget_->device(*this, c, bytes);
  auto block = reinterpret_cast<ze_physical_mem_handle_t>(++id);
  blocks_[block] = {int(c), bytes};
  device_bytes_[c] += bytes;
  return block;
}

void Runtime::vm_map(void *p, size_t bytes, ze_physical_mem_handle_t block) {
  vm_offset(p, bytes);
  EXPECT(blocks_.at(block).second == bytes, "wrong mapping size");
  EXPECT(mapped_.emplace(p, block).second, "remapped a live page");
}

std::vector<Runtime::Extent> Runtime::extents(void *p, size_t bytes) const {
  const auto block = mapped_.at(p);
  const auto [dev, n] = blocks_.at(block);
  EXPECT(n == bytes, "partial extent");
  return {{static_cast<uint8_t *>(p), uint32_t(dev), bytes, block}};
}

void Runtime::retire(const Extent &part) {
  EXPECT(device_bytes_[part.dev] >= part.bytes, "double retirement");
  device_bytes_[part.dev] -= part.bytes;
  EXPECT(blocks_.erase(part.handle), "retired a missing block");
  if (part.va) {
    EXPECT(mapped_.erase(part.va), "retired an unmapped page");
    std::memset(part.va, 0xad, part.bytes);
  }
}

void Runtime::restore(Extent &part) {
  part.handle = vm_create(part.dev, part.bytes);
  if (part.va) vm_map(part.va, part.bytes, part.handle);
}

List::List(Runtime &rt, uint32_t c, Kind k, bool, bool order)
    : rt_(rt), card_(c), ordinal_(0), kind_(k), in_order_(order) {
  ++live_lists;
}
List::~List() { --live_lists; }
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

uint8_t *mapped(ze::Runtime &rt, uint32_t card, size_t n) {
  auto *va = static_cast<uint8_t *>(rt.vm_reserve(card, n));
  rt.vm_map(va, n, rt.vm_create(card, n));
  return va;
}

// The draft rings cover every slot. Check both halves independently before
// testing reassembly on a new last group.
void dflash() {
  constexpr DflashShape s{2, 64, 6, 2, 64, 192, 4, 2, 65, 10000.0f, 8, 1e-6f, 256, 12, 16, 8};
  constexpr uint32_t slots = 3;
  constexpr size_t E = s.embd, Q = s.heads * s.head_dim, K = s.kv_heads * s.head_dim;
  const size_t rows = slots * s.ring_len();
  ze::Runtime a(1, {}, {"A"}), pair(1, {}, {"B", "A"}), b(1, {}, {"B"});
  Transfer copy;
  DflashCardBuffers original, left, right, joined;
  df_dimensions(original, s, 0, 1, slots);
  unsigned seed = 0;
  auto fill = [&]<class T>(T *&p, size_t n) {
    auto *data = static_cast<uint8_t *>(a.alloc_usm(0, n * sizeof(T)));
    p = reinterpret_cast<T *>(data);
    ++seed;
    for (size_t i = 0; i < n * sizeof(T); ++i) data[i] = uint8_t((seed * 61 + i * 23 + i / 131) % 251);
  };
  fill(original.fc, E * s.feat_dim());
  fill(original.projection, E * s.selector_rank);
  fill(original.norm, E);
  fill(original.hnorm, E);
  for (auto &l : original.layers) {
    for (auto p : {&l.in_norm, &l.post_norm}) fill(*p, E);
    for (auto p : {&l.qn, &l.kn}) fill(*p, s.head_dim);
    for (auto p : {&l.abase, &l.mbase}) fill(*p, s.conv_base_elements());
    for (auto p : {&l.akp, &l.mkp}) fill(*p, E * s.kp_dim());
    fill(l.qkv, (Q + 2 * K) * E);
    fill(l.o, Q * E);
    fill(l.gu, 2 * s.ff * E);
    fill(l.down, s.ff * E);
    fill(l.rk, rows * K);
    fill(l.rv, rows * K);
  }
  auto move = [&](DflashCardBuffers &dst, ze::List &up, std::initializer_list<DraftOwner> source) {
    const uint32_t c = up.card(), count = up.runtime().ncards();
    auto upload = [&](const void *data, size_t n) {
      void *ptr = up.runtime().alloc_usm(c, n);
      if (data) std::memcpy(ptr, data, n);
      return ptr;
    };
    df_rebind(dst, s, c, count, slots, upload, up, source, copy);
    EXPECT(!std::memcmp(dst.fc, original.fc, E * s.feat_dim() * 2), "draft projection");
    EXPECT(c ? !dst.projection : !std::memcmp(dst.projection, original.projection, E * s.selector_rank * 2),
           "draft selector owner");
    for (uint32_t i = 0; i < s.layers; ++i) {
      const auto &x = original.layers[i], &y = dst.layers[i];
      auto band = [&](const uint16_t *from, const uint16_t *to, size_t n, size_t width) {
        const auto local = width / count;
        for (size_t r = 0; r < n; ++r)
          EXPECT(!std::memcmp(from + r * width + c * local, to + r * local, 2 * local),
                 "draft layer %u rank %u row %zu", i, c, r);
      };
      band(x.qkv, y.qkv, 1, Q * E);
      band(x.qkv + Q * E, y.qkv + Q * E / count, 2, K * E);
      band(x.o, y.o, E, Q);
      band(x.gu, y.gu, 2, s.ff * E);
      band(x.down, y.down, E, s.ff);
      band(x.rk, y.rk, rows, K);
      band(x.rv, y.rv, rows, K);
    }
  };
  ze::List src(a, 0, ze::List::immediate), dst(b, 0, ze::List::immediate);
  ze::List l(pair, 0, ze::List::immediate), r(pair, 1, ze::List::immediate);
  move(left, l, {{original, &src}});
  move(right, r, {{original, &src}});
  move(joined, dst, {{left, &l}, {right, &r}});
}

void draft_codebooks() {
  struct Scratch {
    std::vector<float> projected;
    float *alloc_host(size_t n) {
      projected.resize(n / sizeof(float));
      return projected.data();
    }
  } rt;
  DflashSelector source{8, 4, std::vector<uint16_t>(128, 7), std::vector<uint16_t>(128, 9)};
  const auto *before = source.predecessor.data(), *after = source.successor.data();
  for (bool accept : {false, true}) {
    DflashSelector target;
    Drain d(Transfer::staging);
    df_rebind_selector(target, source, rt, d);
    EXPECT(target.predecessor.empty() && target.successor.empty(), "doubled selector tables before publication");
    EXPECT(target.rank == 8 && target.top_k == 4 && target.projected == rt.projected.data() &&
               rt.projected.size() == STEP_MAX_ROWS * 8,
           "lost selector dimensions or row workspace");
    if (accept) {
      d.commit();
      EXPECT(target.predecessor.data() == before && target.successor.data() == after, "selector tables not handed off");
    } else {
      d.reverse();
      d.restore();
      EXPECT(source.predecessor.data() == before && source.successor.data() == after, "rollback lost selector tables");
    }
  }
}

void columns() {
  ze::Runtime old(1, {}, {"A"}), next(1, {}, {"B"});
  ze::List a(old, 0, ze::List::immediate), b(next, 0, ze::List::immediate);
  constexpr size_t sp = 13, dp = 11, width = 9, n = Transfer::staging / sp + 7;
  auto *in = mapped(old, 0, n * sp), *out = mapped(next, 0, n * dp);
  for (size_t i = 0; i < n * sp; ++i) in[i] = uint8_t(i % 251);
  std::memset(out, 0xcd, n * dp);
  Transfer t;
  t.copy({&b, out}, {&a, in + sp - width}, width, n, dp, sp);
  for (size_t i = 0; i < n; ++i) {
    EXPECT(!std::memcmp(out + i * dp, in + (i + 1) * sp - width, width), "wrong column at row %zu", i);
    for (size_t j = width; j < dp; ++j) EXPECT(out[i * dp + j] == 0xcd, "overwrote another column");
  }
  EXPECT(t.bounced_bytes() == width * n && t.staged() == Transfer::staging, "wrong column accounting");
}

void repack() {
  ze::Runtime old(1, {}, {"A"}), next(1, {}, {"B", "A"});
  ze::List a(old, 0, ze::List::immediate), b(next, 0, ze::List::immediate), c(next, 1, ze::List::immediate);
  const Region full[] = {{&a, mapped(old, 0, bytes)}};
  const Region pair[] = {{&b, mapped(next, 0, bytes / 4)}, {&c, mapped(next, 1, 3 * bytes / 4)}};
  for (size_t i = 0; i < bytes; ++i) full[0].data[i] = uint8_t(i);
  Transfer t;
  const Transfer::Sizes widths = {bytes / 4, 3 * bytes / 4};
  t.repack(full, {bytes}, pair, widths, [&](auto in, auto out) {
    EXPECT(!in[0].list && !out[0].list && !out[1].list, "slot cut did not run in the staging buffer");
    t.copy(out[0], in[0], 1, bytes / 4, 1, 4);
    t.copy(out[1], in[0].at(1), 3, bytes / 4, 3, 4);
  });
  EXPECT(t.staged() == Transfer::staging && t.bounced_bytes() == bytes, "wrong repack accounting");
  for (size_t i = 0; i < bytes; ++i) {
    const auto value = i % 4 ? pair[1].data[3 * (i / 4) + i % 4 - 1] : pair[0].data[i / 4];
    EXPECT(value == i, "wrong column after splitting a slot");
  }
  std::memset(full[0].data, 0, bytes);
  t.repack(pair, widths, full, {bytes}, [&](auto in, auto out) {
    const Stripe parts[] = {{in[0], 1}, {in[1], 3}};
    t.stripes(out[0], parts, 0, 4, bytes / 4);
  });
  for (size_t i = 0; i < bytes; ++i) EXPECT(full[0].data[i] == i, "lost a byte merging the slot");
  // Shapes larger than the remaining buffer must go through the tiled path, not a second buffer.
  t.repack(full, {Transfer::staging}, pair, widths, [&](auto in, auto out) {
    EXPECT(in[0].list == &a && out[0].list == &b && out[1].list == &c, "oversize slot not tiled");
  });
  EXPECT(t.staged() == Transfer::staging && t.bounced_bytes() == 2 * bytes, "double-charged staging");
}

void links(bool in_source, bool enabled) {
  peer = enabled;
  ze::Runtime old(1, {}, {"A", "B"}), next(1, {}, {"B", "A"});
  Transfer t;
  ze::List a(old, 0, ze::List::immediate), b(next, 0, ze::List::immediate);
  ze::List ab(old, 1, ze::List::immediate), ba(next, 1, ze::List::immediate);
  auto *input = mapped(old, 0, bytes);
  auto *output = mapped(next, 0, bytes);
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
  t.copy({&ba, mapped(next, 1, bytes)}, {&a, input}, bytes);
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
  auto block = old.vm_create(0, bytes);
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
    in[i] = {mapped(old, 0, bytes), bytes, {}};
    std::memset(in[i].va, i + 1, bytes);
    d.range(old, 0, up, in[i], bytes, i);
  }
  for (unsigned c = 0; c < 2; ++c) d.track(next, c, limit, 0);
  try {
    for (unsigned i = 0; i < out.size(); ++i) {
      const unsigned c = i / 2;
      out[i] = {mapped(next, c, bytes), bytes, {}};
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

// The second bank fits entirely in the first bank's tail. Unmap the other
// banks' interiors, then fail at each possible point in the transfer.
void spill() {
  const size_t page = getpagesize(), n = 2 * page + 1;
  std::vector<uint8_t> data(2 * n, 7);
  Drain d(Transfer::staging + 5 * page);
  d.remember(0, data.data(), n);
  d.remember(1, data.data() + n, n);
  d.protect(0, data.data(), n);
  std::memset(data.data(), 11, n);
  EXPECT(d.peak() == Transfer::staging + 3 * page, "did not charge the partial page");
  EXPECT(d.read(data.data())[n - 1] == 7, "missing tail of recovery image");
  try {
    d.protect(1, data.data() + n, n);
    EXPECT(false, "accepted two rounded images above the recovery budget");
  } catch (const std::invalid_argument &) {
    d.reverse();
    d.restore();
  }
  for (auto v : data) EXPECT(v == 7, "damaged spill on refusal");
}

void packed_banks(size_t stop, size_t edges) {
  constexpr std::array<size_t, 5> widths{83, 13, 75, 112, 101};
  std::array<uint8_t, 6 * bytes> original{}, copy{};
  for (size_t i = 0; i < original.size(); ++i) original[i] = uint8_t(i);
  ze::Runtime old(1, {}, {"A"}), next(1, {}, {"A"});
  FixedCache cache;
  cache.reserve(old, 0, original.size(), bytes);
  Drain d(Transfer::staging + original.size() + edges * bytes);
  auto &up = d.reader(old, 0);
  d.source(old, 0, up, original.size());
  std::array<Drain::Bank, widths.size()> banks{};
  size_t mapped = 0, offset = 0;
  for (unsigned i = 0; i < banks.size(); ++i) {
    auto &bank = banks[i];
    bank = cache.take(widths[i]);
    FixedCache::map(old, 0, bank, bytes);
    const auto pages = cache_pages(old, bank, bytes);
    if (pages.va) EXPECT(pages.va == banks[0].va + mapped, "boundary page mapped twice");
    mapped += pages.bytes + (pages.tail ? bytes : 0);
    std::memcpy(bank.va, original.data() + offset, bank.fixed);
    offset += bank.fixed;
    d.range(old, 0, up, bank, bytes, i);
  }
  EXPECT(mapped == original.size(), "extra page per bank");
  d.track(next, 0, original.size(), 0);
  auto *scratch = next.alloc_usm(0, 3 * bytes);
  EXPECT(old.device_bytes(0) == 3 * bytes, "only shared pages should stay mapped");
  void *extra = nullptr;
  try {
    extra = next.alloc_usm(0, 3 * bytes);
    EXPECT(edges == 3, "unbudgeted boundary copy");
  } catch (const std::invalid_argument &) {
    EXPECT(edges < 3, "could not release boundary pages");
  }
  EXPECT(old.device_bytes(0) == (3 - edges) * bytes, "wrong boundary credit");
  offset = 0;
  for (unsigned i = 0; i < banks.size(); ++i) {
    auto &bank = banks[i];
    d.transfer.copy({nullptr, copy.data() + offset}, {&up, bank.va}, bank.fixed);
    if (i < stop)
      d.moved(i, [&, i, offset] {
        d.transfer.copy(d.restore_to({&up, banks[i].va}), {nullptr, copy.data() + offset}, widths[i]);
      }, [] {});
    offset += bank.fixed;
  }
  EXPECT(copy == original, "lost bytes across bank boundary");
  d.reverse();
  if (extra) next.free(extra);
  next.free(scratch);
  d.restore();
  EXPECT(old.device_bytes(0) == original.size(), "wrong backing after rollback");
  EXPECT(!std::memcmp(banks[0].va, original.data(), original.size()), "damaged adjacent bank");
}

void rollback(bool tight) {
  constexpr size_t limit = 3 * bytes;
  ze::Runtime old(1, {}, {"A"});
  Drain d(Transfer::staging + (tight ? 1 : 2) * bytes);
  auto &up = d.reader(old, 0);
  auto *scratch = old.alloc_usm(0, bytes);
  std::array<Drain::Bank, 2> in{};
  for (unsigned i = 0; i < in.size(); ++i) {
    in[i] = {mapped(old, 0, bytes), bytes, {}};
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
        out[i] = {mapped(next, 0, bytes), bytes, {}};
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
  EXPECT(!live_lists, "rollback reported before its transfer reader was destroyed");
  EXPECT(moved == (tight ? 1u : 2u) && inverses == moved, "wrong reverse frontier");
  EXPECT(scratch && old.device_bytes(0) == limit && d.device_peak("A") == limit, "wrong peak or recovery");
  for (unsigned i = 0; i < in.size(); ++i)
    for (size_t j = 0; j < bytes; ++j)
      EXPECT(in[i].va[j] == 10 + i, "failed to reconstruct bank %u", i);
}
}  // namespace

int main() {
  dflash();
  draft_codebooks();
  columns();
  repack();
  links(true, true);
  links(false, true);
  links(false, false);
  spare();
  shrink();
  regroup();
  spill();
  for (size_t edges = 0; edges <= 3; ++edges)
    for (size_t stop = 0; stop <= 5; ++stop) packed_banks(stop, edges);
  rollback(false);
  rollback(true);
}
