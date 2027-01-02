#include "models/shared/reshard.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#include "quant.h"
#include "ze/ze.h"

namespace engine::shared {

namespace {
void rows(ze::List &list, uint8_t *dst, const uint8_t *src, size_t n, size_t w, size_t a, size_t b) {
  if (n == 1 || (w == a && w == b))
    list.copy(dst, src, n * w);
  else
    list.copy_rows(dst, a, src, b, w, n);
  list.synchronize();
}
}  // namespace

void Transfer::exchange(ze::List &owner, void *scratch) {
  if (scratch) exchanges_.push_back({&owner, scratch, owner.runtime().usm_bytes(owner.card(), scratch)});
}

// Either context can supply the peer link. Always issue the write on the source
// device, into a single USM allocation on the receiver, as in the peer probe.
bool Transfer::peer(Region dst, Region src, size_t bytes) {
  for (const auto &receive : exchanges_) {
    if (receive.bytes < bytes || !receive.owner->same_device(*dst.list)) continue;
    if (src.list->can_send(*receive.owner)) {
      src.list->copy(receive.data, src.data, bytes);
      src.list->synchronize();
      return dst.list->copy_from(*receive.owner, dst.data, receive.data, bytes);
    }
    if (&receive.owner->runtime() != &dst.list->runtime()) continue;
    for (const auto &send : exchanges_) {
      if (send.bytes < bytes || !send.owner->same_device(*src.list) || !send.owner->can_send(*receive.owner))
        continue;
      if (!send.owner->copy_from(*src.list, send.data, src.data, bytes)) return false;
      send.owner->copy(receive.data, send.data, bytes);
      send.owner->synchronize();
      dst.list->copy(dst.data, receive.data, bytes);
      dst.list->synchronize();
      return true;
    }
  }
  return false;
}

void Transfer::copy(Region dst, Region src, size_t width, size_t n, size_t dp, size_t sp) {
  if (!n || !width) return;
  if (!dp) dp = width;
  if (!sp) sp = width;
  if (!dst.data || !src.data || dp < width || sp < width || (n > 1 && std::max(dp, sp) > UINT32_MAX))
    throw std::invalid_argument("invalid migration region");
  if (src.list && !parked_.empty()) {
    const auto address = reinterpret_cast<uintptr_t>(src.data);
    auto it = parked_.upper_bound(address);
    if (it != parked_.begin()) {
      --it;
      const size_t offset = address - it->first;
      if (offset < it->second.size()) {
        const size_t tail = it->second.size() - offset;
        if (tail < width || (n - 1) > (tail - width) / sp)
          throw std::logic_error("transfer crosses parked region");
        src = {nullptr, it->second.data() + offset};
      }
    }
  }
  if (width == dp && width == sp) {
    if (n > SIZE_MAX / width) throw std::invalid_argument("migration size overflow");
    width *= n;
    n = 1;
  }
  if (!dst.list && !src.list) {
    for (size_t i = 0; i < n; ++i) std::memcpy(dst.data + i * dp, src.data + i * sp, width);
    return;
  }
  // A USM pointer from the retiring context is not an allocation of the destination context.
  for (size_t col = 0; col < width; col += staging) {
    const size_t w = std::min(staging, width - col);
    // For dense column cuts, read a whole run once instead of making the device
    // walk narrow rows into host memory. Bound both the read amplification and the tile.
    const bool gather = src.list && dst.list && src.list != dst.list && sp > w && sp <= 4 * w && sp <= staging / 2;
    const size_t batch = staging / (gather ? sp : w);
    for (size_t i = 0; i < n; i += batch) {
      const size_t count = std::min(n - i, batch);
      auto *to = dst.data + i * dp + col, *from = src.data + i * sp + col;
      if (!src.list || !dst.list || src.list == dst.list) {
        rows(*(src.list ? src.list : dst.list), to, from, count, w, dp, sp);
      } else {
        if (count == 1 && dst.list->copy_from(*src.list, to, from, w)) {
          direct_ += w;
          continue;
        }
        if (count == 1 && !dst.list->same_device(*src.list) && peer({dst.list, to}, {src.list, from}, w)) {
          peer_ += w;
          direct_ += w;
          continue;
        }
        bounced_ += count * w;
        if (buffer_.size() < count * w) buffer_.resize(staging);
        if (gather) {
          // The slice may start inside a row. Stop at the end of the last slice,
          // and compact in increasing order: a wide slice can overlap its source.
          const size_t extent = (count - 1) * sp + w;
          rows(*src.list, buffer_.data(), from, 1, extent, extent, extent);
          for (size_t j = 1; j < count; ++j)
            std::memmove(buffer_.data() + j * w, buffer_.data() + j * sp, w);
        } else {
          rows(*src.list, buffer_.data(), from, count, w, w, sp);
        }
        rows(*dst.list, to, buffer_.data(), count, w, dp, w);
      }
    }
  }
}

void Transfer::repack(Slots src, Sizes from, Slots dst, Sizes to, const std::function<void(Slots, Slots)> &cut) {
  if (src.empty() || src.size() > from.size() || dst.empty() || dst.size() > to.size())
    throw std::invalid_argument("invalid expert slot count");
  size_t bytes = 0;
  auto fits = [&](Slots slots, Sizes sizes) {
    for (size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].list) continue;
      if (sizes[i] > staging - bytes) return false;
      bytes += sizes[i];
    }
    return true;
  };
  // Oversize slots use the ordinary tiled transfer. Nothing may borrow the buffer
  // for a device-to-device operation while it holds the input or output of a cut.
  if (!fits(src, from) || !fits(dst, to) || !bytes) return cut(src, dst);
  if (buffer_.empty()) buffer_.resize(staging);
  uint8_t *next = buffer_.data();
  auto stage = [&](Slots slots, Sizes sizes) {
    std::array<Region, 2> parts{{{nullptr, nullptr}, {nullptr, nullptr}}};
    for (size_t i = 0; i < slots.size(); ++i) {
      parts[i] = slots[i];
      if (slots[i].list) {
        parts[i] = {nullptr, next};
        next += sizes[i];
      }
    }
    return parts;
  };
  const auto in = stage(src, from), out = stage(dst, to);
  size_t read = 0, written = 0;
  for (size_t i = 0; i < src.size(); ++i) {
    if (!src[i].list) continue;
    copy(in[i], src[i], from[i]);
    read += from[i];
  }
  cut({in.data(), src.size()}, {out.data(), dst.size()});
  for (size_t i = 0; i < dst.size(); ++i) {
    if (!dst[i].list) continue;
    copy(dst[i], out[i], to[i]);
    written += to[i];
  }
  bounced_ += std::min(read, written);
}

void Transfer::stripes(Region dst, std::span<const Stripe> src, size_t first, size_t width, size_t n) {
  if (!width || !n || src.empty() || src.size() > 2 || first > SIZE_MAX - width)
    throw std::invalid_argument("invalid tensor stripe");
  size_t offset = 0, done = 0;
  for (const auto &[region, size] : src) {
    if (!size || offset > SIZE_MAX - size) throw std::invalid_argument("invalid source pitch");
    const auto lo = std::max(first, offset), hi = std::min(first + width, offset + size);
    if (lo < hi) {
      copy(dst.at(done), region.at(lo - offset), hi - lo, n, width, size);
      done += hi - lo;
    }
    offset += size;
  }
  if (done != width) throw std::invalid_argument("tensor cut exceeds source");
}

void Transfer::matrix(uint32_t type, MatrixShard dst, std::span<const MatrixShard> src, uint32_t first,
                      bool columns, uint32_t repeats) {
  const auto block = quant_block_values(type);
  if (!block || !repeats || src.empty() || src.size() > 2 || (columns && first % block) ||
      dst.layout == WeightLayout::vnni_8x16)
    throw std::invalid_argument("unsupported resident matrix cut");
  const bool runs = dst.layout == WeightLayout::quant_runs;
  const uint32_t fields = runs ? quant_nfields(type) : 1;
  const uint64_t count = columns ? uint64_t(dst.rows) * repeats : repeats;
  for (uint32_t f = 0; f < fields; ++f) {
    const auto size = runs ? quant_field_size(type, f) : quant_block_bytes(type);
    auto plane = [&](const MatrixShard &m) -> Stripe {
      if (m.layout != dst.layout || (columns ? m.rows != dst.rows : m.cols != dst.cols) || m.cols % block ||
          (columns ? m.cols / block : m.rows) % repeats)
        throw std::invalid_argument("incompatible matrix shard dimensions or layout");
      const uint64_t blocks = uint64_t(m.rows) * (m.cols / block);
      return {m.region.at(runs ? quant_run_offset(type, f, blocks) : 0), size * (blocks / count)};
    };
    const auto part = plane(dst);
    const auto start = size * (columns ? uint64_t(first / block) : uint64_t(first) * (dst.cols / block));
    if (src.size() == 1) {
      const Stripe one = plane(src[0]);
      stripes(part.region, {&one, 1}, start, part.width, count);
    } else {
      const Stripe pair[] = {plane(src[0]), plane(src[1])};
      stripes(part.region, pair, start, part.width, count);
    }
  }
}

std::vector<PageRun> page_runs(std::span<const uint32_t> mapping, uint32_t old_width, uint32_t new_width,
                               uint32_t source, uint32_t target) {
  if (source >= old_width || target >= new_width || mapping.size() > UINT32_MAX)
    throw std::invalid_argument("invalid page owner");
  std::vector<PageRun> out;
  for (size_t i = source; i < mapping.size(); i += old_width) {
    const uint32_t page = mapping[i];
    if (page == UINT32_MAX || page % new_width != target) continue;
    const uint32_t from = uint32_t(i / old_width), to = page / new_width;
    if (!out.empty() && out.back().from + out.back().count == from && out.back().to + out.back().count == to)
      ++out.back().count;
    else
      out.push_back({from, to, 1});
  }
  return out;
}

}  // namespace engine::shared
