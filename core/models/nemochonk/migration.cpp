#include "models/nemochonk/migration.h"

#include <algorithm>

#include "models/nemochonk/router.h"
#include "quant.h"

namespace engine::nemochonk {
namespace {

using shared::Region;
using shared::Stripe;
constexpr auto planes = ExpertBytes::mxfp4(Router::latent, Experts::hidden);

std::vector<Region> regions(const ResidentView &v, const ResidentExpert &e) {
  if (e.tier == Tier::disk) throw std::logic_error("expected a resident expert");
  std::vector<Region> ranks;
  for (uint32_t r = 0; r < (v.weights.split_host ? 2u : 1u); ++r) {
    if (e.tier == Tier::host) ranks.emplace_back(nullptr, e.data + v.weights.parts.offset(r));
    else ranks.emplace_back(v.up[r], r ? e.data1 : e.data);
  }
  return ranks;
}

}  // namespace

// The split manifest checked at open describes halves, not the cut of the new expert cache.
// Derive its shape checks from resident metadata, including separate packed scale planes.
std::vector<SplitTensor> split_resident(const Weights &w) {
  std::vector<SplitTensor> out;
  for (const auto &[name, t] : w.tensors) {
    auto add = [&](bool scale) {
      const uint64_t bytes = t.plane_bytes(scale);
      const auto rows = t.split == SplitAxis::columns ? t.shape.at(0) : 1;
      const auto stride = bytes / rows;
      const auto width = t.split == SplitAxis::whole ? stride : stride / 2;
      out.push_back({scale ? name + "_scale" : name, rows, width,
                     t.split == SplitAxis::columns ? stride : width});
      check_split(out.back(), t);
    };
    add(false);
    if (t.type == QT_MXFP4) add(true);
  }
  return out;
}

void move_mxfp4(shared::Transfer &copy, ExpertPartition from, std::span<const Region> input,
                ExpertPartition to, std::span<const Region> output) {
  if (input.size() != (from.width(1) ? 2 : 1) || output.size() != (to.width(1) ? 2 : 1))
    throw std::invalid_argument("wrong MXFP4 rank count");
  if (from.cut == to.cut) {
    for (uint32_t r = 0; r < output.size(); ++r) copy.copy(output[r], input[r], from.bytes(r));
    return;
  }
  copy.repack(input, {from.bytes(0), from.bytes(1)}, output, {to.bytes(0), to.bytes(1)}, [&](auto in, auto out) {
    for (uint32_t field : {0, 1, 2, 3}) {
      const auto rows = field < 2 ? 1u : Router::latent;
      const size_t pitch = (field % 2 ? planes.gate_scales : planes.gate) / rows;
      const size_t offset = (field / 2) * (Experts::slot_bytes / 2) + (field % 2) * planes.gate;
      std::vector<Stripe> parts;
      for (uint32_t r = 0; r < in.size(); ++r)
        parts.push_back({in[r].at(from.part(offset, r)), from.part(pitch, r)});
      for (uint32_t r = 0; r < out.size(); ++r)
        copy.stripes(out[r].at(to.part(offset, r)), parts, to.start(pitch, r), to.part(pitch, r), rows);
    }
  });
}

Rebind::Rebind(shared::Drain &guard, std::span<ResidentView> old, ze::Runtime &runtime, Residency &weights,
               const shared::Recycle &pieces)
    : drain(guard), sources(old), rt(runtime), target{weights}, reuse(pieces) {
  for (uint32_t c = 0; c < rt.ncards(); ++c) {
    uploads[c] = std::make_unique<ze::List>(rt, c, ze::List::immediate);
    target.up[c] = uploads[c].get();
  }
}

uint8_t *Rebind::piece() {
  constexpr uint64_t gib = 1ull << 30;
  auto &arena = target.weights.arena();
  const auto &pieces = arena.pieces();
  const auto count = pieces.size();
  bool borrowed = false;
  if (pieces.empty() || pieces.back().used + Experts::slot_bytes > gib) {
    const auto i = reuse.pieces.at(count);
    if (i != shared::Recycle::fresh) {
      drain.adopt(arena.borrow(sources.front().weights.arena(), i));
      borrowed = true;
    }
  }
  auto *p = arena.allocate(Experts::slot_bytes);
  if (!borrowed && pieces.size() != count && !target.weights.host_pool().contains(p)) rt.charge_host(gib);
  return p;
}

void Rebind::trunk(const std::string &name, const Weight &weight, const std::array<uint8_t *, 2> &dest) {
  const auto it = std::find_if(sources.begin(), sources.end(), [&](const ResidentView &v) {
    return v.weights.trunk.contains(name);
  });
  if (it == sources.end()) throw std::logic_error("missing resident " + name);
  const auto &v = *it;
  const uint32_t old = v.weights.split_host && weight.split != SplitAxis::whole ? 2 : 1;
  const auto rows = weight.split == SplitAxis::columns ? weight.shape[0] : 1;
  const size_t pitch = weight.plane_bytes() / rows;
  std::vector<Stripe> parts;
  for (uint32_t r = 0; r < old; ++r)
    parts.push_back({{v.up[r], (r ? v.weights.trunk1 : v.weights.trunk).at(name)}, pitch / old});
  const size_t width = weight.split == SplitAxis::whole ? pitch : pitch / rt.ncards();
  for (uint32_t r = 0; r < rt.ncards(); ++r)
    drain.transfer.stripes({target.up[r], dest[r]}, parts, width == pitch ? 0 : r * width, width, rows);
}

void Rebind::copy(const ResidentView &from, const ResidentView &to, uint32_t i, bool reverse) {
  auto row = [&](const ResidentView &v) -> std::span<const ResidentExpert> {
    if (i == draft_layer) return v.weights.draft_experts;
    return v.weights.row(i);
  };
  const auto a = row(from), b = row(to);
  if (a.size() != b.size()) throw std::logic_error("incompatible resident Nano banks");
  std::vector<uint8_t> packed;
  for (const auto &e : b) {
    auto source = a[e.id];
    if (e.tier == Tier::disk) {
      if (!reverse && source.tier == Tier::host) drain.preserve(source.data);
      continue;
    }
    auto dest = e;
    if (e.tier == Tier::host) {
      if (!reverse && source.tier == Tier::host && source.data == e.data && from.weights.parts.cut == to.weights.parts.cut)
        continue;
      if (!reverse) drain.protect(i, e.data, Experts::slot_bytes);
      else if (!(dest.data = drain.recover(e.data))) continue;
    }
    if (!reverse && source.tier == Tier::host) source.data = drain.read(source.data);
    auto dst = regions(to, dest);
    if (reverse && dest.tier == Tier::gpu)
      for (auto &r : dst) r = drain.restore_to(r);
    if (source.tier != Tier::disk) {
      move_mxfp4(drain.transfer, from.weights.parts, regions(from, source), to.weights.parts, dst);
    } else {
      if (reverse) throw std::logic_error("a disk slot cannot be an undo record");
      auto lease = from.weights.backing().acquire(source.reads());
      packed.resize(Experts::slot_bytes);
      auto *p = packed.data();
      for (uint32_t j : {0, 1, 2, 3}) {
        auto plane = source.plane(lease, j);
        p = std::copy(plane.begin(), plane.end(), p);
      }
      const Region raw{nullptr, packed.data()};
      move_mxfp4(drain.transfer, ExpertPartition{}, {&raw, 1}, to.weights.parts, dst);
    }
  }
}

void Rebind::draft() { copy(sources.back(), target, draft_layer, false); }

void Rebind::bank(uint32_t i) {
  const auto it = std::find_if(sources.begin(), sources.end(), [&](const ResidentView &v) { return v.weights.owns(i); });
  if (it == sources.end()) throw std::logic_error("missing resident Nano bank");
  const auto &a = *it;
  copy(a, target, i, false);
  bool reversible = true;
  for (const auto &e : a.weights.row(i))
    if (e.tier == Tier::gpu && target.weights.row(i)[e.id].tier == Tier::disk) reversible = false;
  std::function<void()> undo;
  if (reversible) undo = [this, &a, i] { copy(target, a, i, true); };
  for (uint32_t c = 0; c < rt.ncards(); ++c)
    drain.replacement(i, rt, c, target.weights.vm_cache_regions(c).at(i), target.weights.vm_block());
  drain.moved(i, std::move(undo), [this, i] {
    for (uint32_t c = 0; c < rt.ncards(); ++c)
      shared::Drain::drop(rt, target.weights.vm_cache_regions(c).at(i), target.weights.vm_block());
  });
}

}  // namespace engine::nemochonk
