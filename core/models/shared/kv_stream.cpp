#include "models/shared/kv_stream.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "step.h"

namespace engine::shared {

HostSlab *init_kv_host(HostPool &pool, uint64_t bytes, uint64_t budget, uint64_t fallback, bool can_stage) {
  if (!bytes || !budget) return nullptr;
  if (can_stage)
    if (auto *slab = pool.alloc_slab(HostPoolTag::kv, bytes, budget)) return slab;
  pool.check_fallback(HostPoolTag::kv, bytes, fallback);
  std::fprintf(stderr, "engine: kv: %s; using ordinary pinned host memory\n",
               can_stage ? "no reserved huge pages for the pool" : "host staging unavailable");
  return nullptr;
}

void flush_dec_kv(void *host, uint32_t page, uint32_t pos, const void *src, size_t row_bytes, uint32_t rows) {
  if (rows > KV_PAGE_CELLS - pos % KV_PAGE_CELLS) throw std::logic_error("KV flush crosses a page");
  std::memcpy(static_cast<uint8_t *>(host) + size_t(kv_cell(page, pos)) * row_bytes, src, rows * row_bytes);
}

KvRing::KvRing(uint32_t slots, uint32_t npp, uint32_t physical, uint32_t per_slot, uint32_t classes, bool staged)
    : npp_(npp), physical_(physical), width_(per_slot), classes_(classes), staged_(staged) {
  if (!slots || !npp || !per_slot || !classes || npp % classes || per_slot % classes || physical % classes ||
      physical < npp || uint64_t(per_slot) * slots >= physical || uint64_t(slots) * npp > UINT32_MAX ||
      uint64_t(physical) + uint64_t(per_slot) * slots > UINT32_MAX / KV_PAGE_CELLS)
    throw std::invalid_argument("invalid streamed KV page layout");
  ids_.assign(size_t(slots) * npp, UINT32_MAX);
  pages_ = ids_;
  owner_.assign(size_t(slots) * per_slot, UINT32_MAX);
}

uint32_t KvRing::index(uint32_t slot, uint32_t page) const {
  if (slot >= ids_.size() / npp_ || page >= npp_) throw std::out_of_range("invalid streamed KV page");
  return slot * npp_ + page;
}

uint32_t KvRing::physical(uint32_t slot, uint32_t logical) const {
  const auto p = ids_[index(slot, logical)];
  if (p == UINT32_MAX) throw std::invalid_argument("unmapped streamed KV page");
  return p;
}

void KvRing::set(uint32_t slot, uint32_t page, uint32_t address) {
  auto &entry = pages_[index(slot, page)];
  if (entry == address) return;
  entry = address;
  if (!dirty_.empty() && dirty_.back().slot == slot && dirty_.back().first + dirty_.back().count == page)
    ++dirty_.back().count;
  else
    dirty_.push_back({slot, page, 1});
}

void KvRing::drop(uint32_t slot, uint32_t page) {
  const auto i = index(slot, page);
  if (pages_[i] < resident()) owner_[pages_[i]] = UINT32_MAX;
  set(slot, page, resident() + (staged_ ? page : ids_[i]));
}

void KvRing::map(uint32_t slot, uint32_t first, std::span<const uint32_t> ids) {
  if (first > npp_ || ids.size() > npp_ - first) throw std::invalid_argument("KV mapping exceeds slot");
  for (uint32_t i = 0; i < ids.size(); ++i)
    if (ids[i] >= physical_ || ids[i] % classes_ != (first + i) % classes_)
      throw std::invalid_argument("invalid streamed KV page class");
  for (auto id : ids) {
    ids_[index(slot, first)] = id;
    drop(slot, first++);
  }
}

std::vector<KvRing::Fetch> KvRing::kvs_claim(uint32_t slot, uint32_t pos, uint32_t count) {
  if (!count || uint64_t(pos) + count > uint64_t(npp_) * KV_PAGE_CELLS)
    throw std::invalid_argument("invalid streamed KV write");
  const auto begin = pos / KV_PAGE_CELLS, end = (pos + count - 1) / KV_PAGE_CELLS + 1;
  const auto first = std::max(begin, end > width_ ? end - width_ : 0);
  std::vector<Fetch> fetch;
  for (auto p = first; p < end; ++p) {
    const auto page = physical(slot, p);
    const auto dest = slot * width_ + p % width_;
    const auto old = owner_[dest];
    if (old == p) continue;
    if (old != UINT32_MAX) drop(slot, old);
    if (p == begin && pos % KV_PAGE_CELLS) fetch.push_back({page, dest});
    owner_[dest] = p;
    set(slot, p, dest);
  }
  return fetch;
}

void KvRing::kvs_drop(uint32_t slot, uint32_t pages) {
  if (!pages) return;
  index(slot, 0);
  for (uint32_t i = 0; i < width_; ++i) {
    const auto p = owner_[slot * width_ + i];
    if (p < pages) drop(slot, p);
  }
}

void KvRing::invalidate(std::span<const uint32_t> physical_ids) {
  if (physical_ids.empty()) return;
  std::unordered_set<uint32_t> written(physical_ids.begin(), physical_ids.end());
  for (uint32_t i = 0; i < resident(); ++i) {
    const auto p = owner_[i];
    if (p != UINT32_MAX && written.contains(physical(i / width_, p))) drop(i / width_, p);
  }
}

std::vector<KvRing::Change> KvRing::changes() {
  auto out = std::exchange(dirty_, {});
  if (out.size() < 2) return out;
  std::sort(out.begin(), out.end(), [](auto a, auto b) {
    return a.slot != b.slot ? a.slot < b.slot : a.first < b.first;
  });
  size_t n = 0;
  for (auto c : out) {
    if (n && out[n - 1].slot == c.slot && c.first <= out[n - 1].first + out[n - 1].count)
      out[n - 1].count = std::max(out[n - 1].count, c.first + c.count - out[n - 1].first);
    else
      out[n++] = c;
  }
  out.resize(n);
  return out;
}

}  // namespace engine::shared
