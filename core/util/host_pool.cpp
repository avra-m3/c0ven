#include "util/host_pool.h"

#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace engine {

const char *host_pool_tag_name(HostPoolTag tag) {
  switch (tag) {
    case HostPoolTag::arena: return "arena";
    case HostPoolTag::ngram: return "ngram";
    case HostPoolTag::kv: return "kv";
    case HostPoolTag::checkpoints: return "checkpoints";
    case HostPoolTag::vision: return "vision";
  }
  return "unknown";
}

uint8_t *HostSlab::carve(size_t bytes, size_t align) {
  if (!base_) throw std::logic_error("HostSlab::carve on empty slab");
  if (align == 0 || (align & (align - 1)) != 0) throw std::logic_error("HostSlab::carve alignment must be a power of 2");
  const size_t mask = align - 1;
  if (used_bytes_ > SIZE_MAX - mask) throw std::logic_error("HostSlab::carve overflow");
  const size_t start = (used_bytes_ + mask) & ~mask;
  if (bytes > payload_bytes_ || start > payload_bytes_ - bytes)
    throw std::logic_error(std::string("HostSlab::carve out of bounds for ") + host_pool_tag_name(tag_));
  used_bytes_ = start + bytes;
  return base_ + start;
}

size_t HostPool::detect_huge_page_size() {
  std::ifstream f("/proc/meminfo");
  if (!f) return 2ull << 20;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("Hugepagesize:", 0) != 0) continue;
    std::istringstream ss(line.substr(13));
    uint64_t val = 0;
    std::string unit;
    if ((ss >> val) && val > 0) {
      if (ss >> unit && unit == "kB") return (size_t)val * 1024;
      return (size_t)val;
    }
  }
  return 2ull << 20;
}

HostPool::HostPool() : HostPool(Hooks{}) {}

HostPool::HostPool(Hooks hooks) : hooks_(std::move(hooks)) {
  huge_page_size_ = hooks_.huge_page_size ? hooks_.huge_page_size : detect_huge_page_size();
}

HostPool::~HostPool() {
  for (auto it = mappings_.rbegin(); it != mappings_.rend(); ++it)
    if (it->owned) do_unmap(it->base, it->mapped_bytes);
}

size_t HostPool::round_up_page(size_t n) const {
  if (n == 0) return 0;
  if (n > SIZE_MAX - (huge_page_size_ - 1)) throw std::overflow_error("host slab size overflow");
  return ((n - 1) / huge_page_size_ + 1) * huge_page_size_;
}

void *HostPool::do_map(void *addr, size_t len, int prot, int flags) {
  if (hooks_.map) return hooks_.map(addr, len, prot, flags);
  return ::mmap(addr, len, prot, flags, -1, 0);
}

void HostPool::do_unmap(void *addr, size_t len) {
  if (!addr || !len) return;
  if (hooks_.unmap)
    hooks_.unmap(addr, len);
  else
    ::munmap(addr, len);
}

void HostPool::remove_tag_mappings(HostPoolTag tag) {
  for (size_t i = mappings_.size(); i-- > 0;) {
    if (mappings_[i].tag != tag) continue;
    if (mappings_[i].owned) do_unmap(mappings_[i].base, mappings_[i].mapped_bytes);
    mappings_.erase(mappings_.begin() + (ptrdiff_t)i);
  }
}

std::function<void()> HostPool::borrow_piece(HostPool &from, uint8_t *base) {
  if (&from == this) throw std::logic_error("cannot borrow from the same pool");
  std::scoped_lock lock(mappings_mu_, from.mappings_mu_);
  auto lookup = [base](HostPool &pool) {
    return std::find_if(pool.mappings_.begin(), pool.mappings_.end(),
                        [base](const auto &m) { return m.tag == HostPoolTag::arena && m.base == base; });
  };
  const auto it = lookup(from);
  if (it == from.mappings_.end() || !it->owned || lookup(*this) != mappings_.end())
    throw std::logic_error("invalid borrowed arena mapping");
  std::function<void()> commit = [this, &from, lookup] {
    std::scoped_lock both(mappings_mu_, from.mappings_mu_);
    lookup(from)->owned = false;
    lookup(*this)->owned = true;
  };
  mappings_.emplace_back(*it).owned = false;
  return commit;
}

void *HostPool::alloc_arena_piece(size_t bytes, size_t piece_index) {
  if (bytes == 0) return nullptr;
  std::lock_guard lock(mappings_mu_);
  if (mappings_.size() == mappings_.capacity()) mappings_.reserve(2 * mappings_.size() + 1);
  void *m = do_map(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB);
  if (m != MAP_FAILED) {
    mappings_.push_back({static_cast<uint8_t *>(m), bytes, bytes, HostPoolTag::arena, true});
    return m;
  }
  if (!arena_short_) {
    const int e = errno;
    std::fprintf(stderr,
                 "engine: the arena: no reserved huge pages for piece %zu (mmap: %s); it and the pieces after it "
                 "are in the process's own memory\n",
                 piece_index, std::strerror(e));
    arena_short_ = true;
  }
  return nullptr;
}

uint8_t *HostPool::map_ngram_ram(size_t ram_bytes, size_t huge_bytes, size_t *out_ordinary_bytes) {
  if (out_ordinary_bytes) *out_ordinary_bytes = 0;
  std::lock_guard lock(mappings_mu_);
  const int anon = MAP_PRIVATE | MAP_ANONYMOUS;
  if (huge_bytes == 0) {
    mappings_.reserve(mappings_.size() + 1);
    void *m = do_map(nullptr, ram_bytes, PROT_READ | PROT_WRITE, anon);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map " + std::to_string(ram_bytes) + " B for the n-gram table");
    if (!hooks_.map) madvise(m, ram_bytes, MADV_HUGEPAGE);
    mappings_.push_back({static_cast<uint8_t *>(m), ram_bytes, ram_bytes, HostPoolTag::ngram, false});
    if (out_ordinary_bytes) *out_ordinary_bytes = ram_bytes;
    return static_cast<uint8_t *>(m);
  }
  // A range aligned to 1 GiB, the largest huge page, then the two parts mapped over it.
  constexpr size_t kAlignHuge = 1ull << 30;
  if (std::max(huge_bytes, ram_bytes) > SIZE_MAX - kAlignHuge) throw std::overflow_error("n-gram span overflow");
  const size_t huge = huge_bytes, rest = huge >= ram_bytes ? 0 : ram_bytes - huge, span = huge + rest;
  mappings_.reserve(mappings_.size() + (rest ? 2 : 1));
  void *r = do_map(nullptr, span + kAlignHuge, PROT_NONE, anon | MAP_NORESERVE);
  if (r == MAP_FAILED) throw std::runtime_error("cannot reserve addresses for the n-gram table");
  uint8_t *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(r) + kAlignHuge - 1) & ~(kAlignHuge - 1));
  const size_t lead = (size_t)(base - static_cast<uint8_t *>(r)), tail = kAlignHuge - lead;
  if (lead) do_unmap(r, lead);
  if (tail) do_unmap(base + span, tail);
  void *h = do_map(base, huge, PROT_READ | PROT_WRITE, anon | MAP_FIXED | MAP_HUGETLB);
  if (h == MAP_FAILED) {
    const int e = errno;
    do_unmap(base, span);
    std::fprintf(stderr,
                 "engine: the n-gram table: no reserved huge pages for %.2f GiB (mmap: %s); it stays in the file\n",
                 huge / double(1ull << 30), std::strerror(e));
    return nullptr;
  }
  if (rest) {
    void *o = do_map(base + huge, rest, PROT_READ | PROT_WRITE, anon | MAP_FIXED);
    if (o == MAP_FAILED) {
      do_unmap(base + huge, rest);
      do_unmap(base, huge);
      throw std::runtime_error("cannot map " + std::to_string(rest) + " B for the n-gram table");
    }
    if (!hooks_.map) madvise(o, rest, MADV_HUGEPAGE);
    if (out_ordinary_bytes) *out_ordinary_bytes = rest;
  }
  mappings_.push_back({base, huge, std::min(ram_bytes, huge), HostPoolTag::ngram, true});
  if (rest) mappings_.push_back({base + huge, rest, rest, HostPoolTag::ngram, false});
  return base;
}

uint8_t *HostPool::map_ngram_cache(size_t huge_bytes) {
  if (huge_bytes == 0) return nullptr;
  std::lock_guard lock(mappings_mu_);
  mappings_.reserve(mappings_.size() + 1);
  void *m = do_map(nullptr, huge_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE);
  if (m == MAP_FAILED) {
    const int e = errno;
    std::fprintf(stderr,
                 "engine: the n-gram cache: no reserved huge pages for %.2f GiB (mmap: %s); it keeps its default "
                 "size in the process's own memory\n",
                 huge_bytes / double(1ull << 30), std::strerror(e));
    return nullptr;
  }
  mappings_.push_back({static_cast<uint8_t *>(m), huge_bytes, huge_bytes, HostPoolTag::ngram, true});
  return static_cast<uint8_t *>(m);
}

uint8_t *HostPool::claim_padding(HostPoolTag tag, size_t bytes) {
  if (!bytes || (tag != HostPoolTag::kv && tag != HostPoolTag::ngram)) return nullptr;
  std::lock_guard lock(mappings_mu_);
  for (auto &m : mappings_) {
    if (m.tag != tag || !m.hugetlb || m.padding_claimed) continue;
    const size_t slack = m.mapped_bytes - m.payload_bytes;
    const size_t pad = (-m.payload_bytes) & 63;
    if (pad > slack || bytes > slack - pad) return nullptr;
    m.padding_claimed = true;
    return m.base + m.payload_bytes + pad;
  }
  return nullptr;
}

void HostPool::release_ngram() {
  std::lock_guard lock(mappings_mu_);
  remove_tag_mappings(HostPoolTag::ngram);
}

HostSlab *HostPool::alloc_slab(HostPoolTag tag, size_t payload_bytes, size_t budget_bytes) {
  if (tag == HostPoolTag::arena || tag == HostPoolTag::ngram)
    throw std::logic_error("alloc_slab serves KV, checkpoint and vision slabs");
  const size_t idx = tag_index(tag);
  std::lock_guard lock(mappings_mu_);
  if (slabs_[idx]) throw std::logic_error(std::string("duplicate HostPool slab for ") + host_pool_tag_name(tag));
  if (payload_bytes == 0 || budget_bytes == 0) return nullptr;
  const size_t need = round_up_page(payload_bytes);
  if (need > budget_bytes) {
    std::fprintf(stderr,
                 "engine: %s: slab %.2f GiB exceeds reserved hugepage budget %.2f GiB; using ordinary host memory\n",
                 host_pool_tag_name(tag), need / double(1ull << 30), budget_bytes / double(1ull << 30));
    return nullptr;
  }
  mappings_.reserve(mappings_.size() + 1);
  void *m = do_map(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE);
  if (m == MAP_FAILED) {
    const int e = errno;
    std::fprintf(stderr,
                 "engine: %s: no reserved huge pages for %.2f GiB (mmap: %s); using ordinary host memory\n",
                 host_pool_tag_name(tag), need / double(1ull << 30), std::strerror(e));
    return nullptr;
  }
  try {
    slabs_[idx] = std::make_unique<HostSlab>(static_cast<uint8_t *>(m), need, payload_bytes, tag);
  } catch (...) {
    do_unmap(m, need);
    throw;
  }
  mappings_.push_back({static_cast<uint8_t *>(m), need, payload_bytes, tag, true});
  return slabs_[idx].get();
}

void HostPool::check_fallback(HostPoolTag tag, uint64_t bytes, uint64_t limit) {
  const uint64_t used = tag == HostPoolTag::checkpoints ? kv_fallback_bytes_ : 0;
  if (used > limit || bytes > limit - used)
    throw std::runtime_error(std::string(host_pool_tag_name(tag)) +
                             ": huge-page fallback exceeds the ordinary host memory limit");
  if (tag == HostPoolTag::kv) kv_fallback_bytes_ = bytes;
}

HostSlab *HostPool::slab(HostPoolTag tag) { return slabs_[tag_index(tag)].get(); }

const HostSlab *HostPool::slab(HostPoolTag tag) const { return slabs_[tag_index(tag)].get(); }

void HostPool::release_slab(HostPoolTag tag) {
  const size_t idx = tag_index(tag);
  std::lock_guard lock(mappings_mu_);
  slabs_[idx].reset();
  remove_tag_mappings(tag);
}

uint64_t HostPool::payload_bytes(HostPoolTag tag) const {
  std::lock_guard lock(mappings_mu_);
  uint64_t sum = 0;
  for (const Mapping &m : mappings_)
    if (m.tag == tag && m.hugetlb) sum += m.payload_bytes;
  return sum;
}

uint64_t HostPool::mapped_bytes(HostPoolTag tag) const {
  std::lock_guard lock(mappings_mu_);
  uint64_t sum = 0;
  for (const Mapping &m : mappings_)
    if (m.tag == tag && m.hugetlb) sum += m.mapped_bytes;
  return sum;
}

uint64_t HostPool::total_mapped_bytes() const {
  std::lock_guard lock(mappings_mu_);
  uint64_t sum = 0;
  for (const Mapping &m : mappings_)
    if (m.hugetlb) sum += m.mapped_bytes;
  return sum;
}

bool HostPool::contains(const void *p) const {
  if (!p) return false;
  std::lock_guard lock(mappings_mu_);
  const auto addr = reinterpret_cast<uintptr_t>(p);
  for (const Mapping &m : mappings_) {
    const auto lo = reinterpret_cast<uintptr_t>(m.base);
    if (addr >= lo && addr - lo < m.mapped_bytes) return true;
  }
  return false;
}

}  // namespace engine
