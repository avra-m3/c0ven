#include "models/nemochonk/residency.h"

#include <algorithm>
#include <bitset>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <stdexcept>

#include "load/mxfp8.h"
#include "quant.h"
#include "ze/ze.h"

namespace engine::nemochonk {
namespace {

constexpr uint64_t gib = 1ull << 30, slice = 32ull << 20, alignment = 256;
constexpr uint32_t layers = 28, per_layer = 512, slots = 10;
constexpr uint64_t values = 4096 * 768, codes = values / 2, scales = values / quant_block_values(QT_MXFP4);
constexpr uint64_t packed = 2 * (codes + scales);
// Each part is a whole number of blocks. An unaligned start adds at most one block.
static_assert(codes % DirectReader::kAlign == 0 && scales % DirectReader::kAlign == 0);
constexpr uint64_t slot_bytes = packed + 4 * DirectReader::kAlign;
static_assert(slots * packed <= slice);
static_assert(gib + layers * per_layer / (gib / packed) * (gib % packed) +
              slots * slot_bytes + slice + DirectReader::kAlign < 3 * gib);

uint64_t host_budget(const ze::Runtime &rt, const std::vector<LayerPlan> &plan) {
  if (rt.ncards() != 1) throw std::invalid_argument("Nano residency requires exactly one visible card");
  if (plan.size() != layers) throw std::invalid_argument("expected 28 Nano MoE layers");
  std::set<uint32_t> seen;
  uint64_t count = 0;
  for (const auto &p : plan) {
    if (!seen.insert(p.layer).second || uint64_t(p.gpu) + p.host + p.disk != per_layer)
      throw std::invalid_argument("duplicate layer or wrong expert count at layer " + std::to_string(p.layer));
    if (!p.order.empty()) {
      std::bitset<per_layer> ids;
      for (auto id : p.order) ids.set(id);
      if (p.order.size() != per_layer || !ids.all())
        throw std::invalid_argument("invalid expert permutation at layer " + std::to_string(p.layer));
    }
    count += p.host;
  }
  return cpu::Arena::piece_budget(gib, packed, count);
}

void check_span(const Weights &w, const DiskSpan &s, uint64_t bytes, const std::string &name) {
  if (s.shard >= w.paths.size() || !bytes || s.bytes != bytes)
    throw std::runtime_error(name + ": invalid shard or byte count");
  DirectReader::span(s.offset, s.bytes);
}

}  // namespace

ExpertWeights ResidentExpert::cpu_weights(const DiskBacking::Lease *lease) const {
  if (tier == Tier::gpu || (tier == Tier::disk) != bool(lease) || (!lease && !data))
    throw std::invalid_argument("expected host expert or disk lease");
  auto plane = [&](size_t i) {
    if (!lease) return static_cast<const uint8_t *>(data + (i / 2) * (packed / 2) + (i % 2) * codes);
    auto part = lease->part(i);
    if (part.size() != spans[i].bytes) throw std::invalid_argument("wrong expert plane size");
    return part.data();
  };
  ExpertWeights result;
  result.gate = plane(0);
  result.gate_scales = plane(1);
  result.down = plane(2);
  result.down_scales = plane(3);
  return result;
}

std::array<DiskSpan, 4> expert_spans(const Weights &w, uint32_t layer, uint32_t id) {
  const auto base = "layers." + std::to_string(layer) + ".experts." + std::to_string(id);
  auto matrix = [&](const std::string &name, uint64_t rows, uint64_t cols) -> const Weight & {
    const auto it = w.tensors.find(name);
    if (it == w.tensors.end()) throw std::runtime_error(name + ": missing expert weight");
    const auto &t = it->second;
    if (t.type != QT_MXFP4 || !t.scale || t.qscale || t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols)
      throw std::runtime_error(name + ": invalid packed expert");
    check_span(w, t.data, codes, name);
    check_span(w, *t.scale, scales, name);
    return t;
  };
  const auto &w1 = matrix(base + ".w1.weight", 4096, 768);
  const auto &w2 = matrix(base + ".w2.weight", 768, 4096);
  return {w1.data, *w1.scale, w2.data, *w2.scale};
}

namespace {
uint64_t padded(uint64_t bytes) {
  return (bytes + alignment - 1) / alignment * alignment;
}

void load_batch(DirectReader &reader, DiskBacking &backing, ze::List &copy, uint8_t *stage,
                std::span<const ResidentExpert> batch) {
  std::array<DiskBacking::Lease, slots> leases;
  const bool gpu = batch.front().tier == Tier::gpu;
  reader.pool().run(batch.size(), [&](uint64_t i) {
    const auto &e = batch[i];
    leases[i] = backing.acquire(e.spans);
    auto *dst = gpu ? stage + i * packed : e.data;
    for (size_t j = 0; j < e.spans.size(); ++j) {
      const auto part = leases[i].part(j);
      std::memcpy(dst, part.data(), part.size());
      dst += part.size();
    }
  });
  if (gpu) {
    copy.copy(batch.front().data, stage, batch.size() * packed);
    copy.synchronize();
  }
}

}  // namespace

void Residency::Free::operator()(uint8_t *p) const noexcept {
  try {
    rt.free(p);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "engine: Nano allocation release: %s\n", e.what());
  }
}

Residency::Residency(ze::Runtime &rt, const Weights &w, const std::vector<LayerPlan> &plan)
    : arena_(gib, cpu::Arena::Policy::thp, host_budget(rt, plan)),
      reader_(w.paths), backing_(reader_, slots, slot_bytes) {
  experts.reserve(layers * per_layer);
  for (const auto &p : plan) {
    for (uint32_t slot = 0; slot < per_layer; ++slot) {
      const auto id = p.order.empty() ? slot : p.order[slot];
      const auto tier = slot < p.gpu ? Tier::gpu : slot < p.gpu + p.host ? Tier::host : Tier::disk;
      experts.push_back({p.layer, id, tier, nullptr, expert_spans(w, p.layer, id)});
      if (tier == Tier::gpu) experts.back().slot = slot;
    }
  }

  uint64_t payload = 0;
  for (const auto &[name, t] : w.tensors) {
    if (t.type == QT_MXFP4) continue;
    if ((t.type != QT_BF16 && t.type != QT_F32) || t.scale || t.shape.empty())
      throw std::runtime_error(name + ": invalid trunk weight");
    uint64_t bytes = t.type == QT_BF16 ? 2 : 4;
    for (auto dim : t.shape) {
      if (!dim || dim > 2 * gib / bytes) throw std::runtime_error(name + ": invalid trunk shape");
      bytes *= dim;
    }
    check_span(w, t.data, bytes, name);
    if (t.qscale) {
      if (t.type != QT_BF16 || t.shape.size() != 2 || t.shape[1] % 32)
        throw std::runtime_error(name + ": invalid MXFP8 projection");
      check_span(w, *t.qscale, bytes / 16, name);
    }
    payload += bytes;
    trunk.emplace(name, nullptr);
  }
  if (trunk.empty() || trunk.size() + experts.size() * 2 != w.tensors.size())
    throw std::runtime_error("incomplete Nano weight coverage");

  auto allocate = [&](uint64_t bytes) {
    Allocation block(static_cast<uint8_t *>(rt.alloc_device(0, bytes, alignment)), Free{rt});
    if (!block || reinterpret_cast<uintptr_t>(block.get()) % alignment)
      throw std::runtime_error("invalid Nano device address");
    device_.push_back(std::move(block));
    return device_.back().get();
  };
  const auto before = rt.device_bytes(0);
  // O_DIRECT needs pinnable process pages. The driver's host mapping can reject pread with EFAULT.
  auto scratch = aligned_buffer(slice + DirectReader::kAlign);
  Allocation stage(static_cast<uint8_t *>(rt.alloc_host(slice)), Free{rt});
  ze::List copy(rt, 0, ze::List::immediate, true);
  uint64_t allocated = 0;
  for (auto it = trunk.begin(); it != trunk.end();) {
    auto end = it;
    uint64_t size = 0;
    while (end != trunk.end()) {
      const auto n = padded(w.tensors.at(end->first).data.bytes);
      if (size && size + n > gib) break;
      size += n;
      ++end;
    }
    auto *dst = allocate(size);
    allocated += size;
    for (; it != end; ++it) {
      it->second = dst;
      const auto &weight = w.tensors.at(it->first);
      const auto &s = weight.data;
      for (uint64_t pos = 0; pos < s.bytes; pos += slice) {
        const auto n = std::min(slice, s.bytes - pos);
        const auto *src = reader_.read(s.shard, s.offset + pos, n, scratch.get());
        std::memcpy(stage.get(), src, n);
        if (weight.qscale) {
          const auto &q = *weight.qscale;
          const auto *scale = reader_.read(q.shard, q.offset + pos / 16, n / 16, scratch.get());
          constexpr uint64_t piece = DirectReader::kPiece;
          static_assert(piece % 64 == 0 && slice % piece == 0);
          // Pool workers must return normally, even for a malformed checkpoint.
          std::array<std::exception_ptr, slice / piece> errors{};
          reader_.pool().run((n + piece - 1) / piece, [&](uint64_t i) {
            const auto start = i * piece, bytes = std::min(piece, n - start);
            try {
              mxfp8_roundtrip({stage.get() + start, bytes}, {scale + start / 16, bytes / 16});
            } catch (...) {
              errors[i] = std::current_exception();
            }
          });
          for (const auto &error : errors)
            if (error) std::rethrow_exception(error);
        }
        copy.copy(dst + pos, stage.get(), n);
        copy.synchronize();
      }
      dst += padded(s.bytes);
    }
  }
  if (rt.device_bytes(0) - before != allocated) throw std::runtime_error("Nano trunk allocation mismatch");
  scratch.reset();

  uint64_t gpu = 0, host = 0, disk = 0;
  size_t first = 0;
  for (const auto &p : plan) {
    auto layer = std::span(experts).subspan(first, per_layer);
    first += per_layer;
    auto *cache = p.gpu ? allocate(p.gpu * packed) : nullptr;
    for (auto &e : layer) {
      if (e.tier == Tier::disk) {
        disk += packed;
        continue;
      }
      if (e.tier == Tier::gpu) {
        e.data = cache + e.slot * packed;
        gpu += packed;
      } else {
        e.data = arena_.allocate(packed);
        host += packed;
      }
      if (!e.data || reinterpret_cast<uintptr_t>(e.data) % alignment)
        throw std::runtime_error("invalid Nano expert address");
    }
    for (auto range : {layer.first(p.gpu), layer.subspan(p.gpu, p.host)}) {
      while (!range.empty()) {
        const auto n = std::min<size_t>(slots, range.size());
        load_batch(reader_, backing_, copy, stage.get(), range.first(n));
        range = range.subspan(n);
      }
    }
    // Batched copies need contiguous cache slots. Routing indexes the finished layer by ID.
    if (!p.order.empty())
      std::sort(layer.begin(), layer.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
  }
  stage.reset();
  uint64_t used = 0;
  for (const auto &piece : arena_.pieces()) used += piece.used;
  if (used != host || rt.device_bytes(0) - before != allocated + gpu || gpu + host + disk != experts.size() * packed)
    throw std::runtime_error("Nano expert residency byte mismatch");
  arena_.settle();
  std::fprintf(stderr, "engine: Nano bytes: trunk payload %" PRIu64 ", allocated %" PRIu64
                       "; packed experts GPU %" PRIu64 ", host %" PRIu64 ", disk %" PRIu64
                       "; arena mapped %" PRIu64 "\n",
               payload, allocated, gpu, host, disk, arena_.pieces().size() * gib);
}

}  // namespace engine::nemochonk
