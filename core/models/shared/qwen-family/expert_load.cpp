// Stream batches of Qwen experts into cache slots and the host arena.
#include "models/shared/qwen-family/expert_load.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <thread>

#include "load/routing.h"
#include "load/runs.h"
#include "step.h"
#include "models/shared/quant_ops.h"
#include "models/shared/groups.h"
#include "models/shared/routing_profile.h"
#include "models/shared/qwen-family/expert_batch.h"
#include "util/parallel.h"

namespace engine::qwen_family {

using model_ops::blk;
using model_ops::write_down;

HostLayer::HostLayer(shared::ExpertBank b, const GgufTensor &g, const GgufTensor &u, const GgufTensor &d)
    : bank(b), product(ExpertProduct::swiglu({g.type, d.type, b.inputs, b.hidden})),
      gate_bytes(product.bytes().gate), down_bytes(product.bytes().down), gate_row_bytes(gate_bytes / b.hidden) {
  if (!b.experts || b.inputs != b.outputs || g.type != u.type || g.shape != u.shape ||
      g.shape != std::vector<uint64_t>{b.inputs, b.hidden, b.experts} ||
      d.shape != std::vector<uint64_t>{b.hidden, b.outputs, b.experts} ||
      g.bytes != u.bytes || g.bytes % b.experts || d.bytes % b.experts ||
      g.bytes / b.experts != gate_bytes || d.bytes / b.experts != down_bytes)
    throw std::invalid_argument("expert matrices do not match bank " + std::to_string(b.id));
  matrices = {{{g.shard, g.offset, gate_bytes}, {u.shard, u.offset, gate_bytes}, {d.shard, d.offset, down_bytes}}};
}

std::vector<std::unique_ptr<HostLayer>> bind_experts(const GgufModel &file, const shared::BankLayout &banks) {
  std::vector<std::unique_ptr<HostLayer>> layers;
  for (const auto &bank : banks.target()) {
    const auto &gate = file.tensor(blk(bank.layer, "ffn_gate_exps.weight"));
    const auto &up = file.tensor(blk(bank.layer, "ffn_up_exps.weight"));
    const auto &down = file.tensor(blk(bank.layer, "ffn_down_exps.weight"));
    layers.push_back(std::make_unique<HostLayer>(bank, gate, up, down));
  }
  return layers;
}

std::unique_ptr<shared::ExpertResidency> disk_tier(const GgufModel &file, std::span<const uint32_t> host,
                                                  std::span<const std::unique_ptr<HostLayer>> layers, uint32_t cards,
                                                  unsigned threads, DirectReader::Handles files) {
  if (host.size() != layers.size()) throw std::invalid_argument("invalid host expert cap count");
  uint64_t max_bytes = 0;
  uint32_t used = 0;
  for (size_t i = 0; i < host.size(); ++i) {
    const auto &layer = *layers[i];
    if (host[i] > layer.bank.experts) throw std::invalid_argument("invalid host expert cap");
    max_bytes = std::max(max_bytes, layer.read_slot_bytes());
    used = std::max(used, layer.bank.used);
  }
  const size_t leases = std::max<size_t>(cards, size_t(STEP_MAX_ROWS) * used);
  return std::make_unique<shared::ExpertResidency>(file.files(), leases, 1, max_bytes, nullptr, threads, std::move(files));
}

ExpertCache HostLayer::cache_layout(uint32_t width, uint32_t cut) {
  const auto &s = product.spec();
  if (!width || width > 2) throw std::invalid_argument("invalid expert rank count");
  const auto block = quant_block_values(s.down_type);
  down_parts = width;
  for (uint32_t r = 0; r < width; ++r) {
    const auto [first, rows] = shared::rank_range(s.hidden, width, r, cut);
    if (rows % block || rows / block > UINT16_MAX) throw std::invalid_argument("invalid expert rank split");
    const uint64_t up = shared::align256(rows * gate_row_bytes);
    const uint64_t down = down_bytes * rows / s.hidden;
    slices[r] = {first, rows, down_bytes * first / s.hidden, down,
                 {s.gate_type, s.down_type, nullptr, 2 * up + shared::align256(down), up, 2 * up}};
  }
  return slices[0].layout;
}

uint64_t HostLayer::read_slot_bytes() const {
  constexpr uint64_t page = DirectReader::kAlign;
  return ((2 * gate_bytes + down_bytes + page - 1) / page + 6) * page;
}

void HostLayer::store_piece(uint8_t *dst, const DiskBacking::Lease &lease) const {
  std::memcpy(dst, lease.part(0).data(), gate_bytes);
  std::memcpy(dst + gate_bytes, lease.part(1).data(), gate_bytes);
  store_down(dst + 2 * gate_bytes, lease.part(2).data());
}

void HostLayer::store_down(uint8_t *dst, const uint8_t *src) const {
  const auto stride = down_bytes / bank.outputs;
  if (down_parts == 1 || slices[0].rows == slices[1].rows)
    return write_down(dst, src, bank.outputs, stride, down_parts);
  for (const auto &s : slices) {
    const auto row = s.down / bank.outputs;
    for (uint32_t i = 0; i < bank.outputs; ++i)
      std::memcpy(dst + s.down0 + i * row, src + i * stride + s.down0 / bank.outputs, row);
  }
}

void place_experts(HostLayer &hl, const ExpertPlacement &plan, std::span<const uint64_t> profile,
                   const std::function<uint8_t *(uint64_t)> &piece, std::span<float> rank) {
  const auto &[n, cap, positions] = plan;
  const auto experts = hl.bank.experts;
  if (!hl.slices[0].layout.slot_bytes || !hl.slot_of.empty() || n > experts || cap > experts || positions > experts)
    throw std::invalid_argument("invalid expert placement");
  hl.slot_of.assign(experts, -1);
  hl.stage_of.assign(experts, -1);
  auto priority = expert_priority(experts, profile);
  if (!rank.empty()) {
    if (rank.size() != experts) throw std::invalid_argument("invalid expert rank table");
    for (uint32_t i = 0; i < experts; ++i) rank[priority[i]] = float(experts - i);
  }
  const auto order = expert_slots(std::move(priority), n);
  std::vector<bool> resident(experts);
  const uint32_t host = std::min(uint32_t(experts - n), cap);
  const shared::TierCounts tiers{uint32_t(n), host, uint32_t(experts - n - host)};
  for (uint32_t i = 0; i < experts; ++i) {
    const auto tier = tiers.at(i);
    if (tier == shared::ExpertTier::gpu) hl.slot_of[order[i]] = int32_t(i);
    resident[order[i]] = tier == shared::ExpertTier::host;
  }
  hl.weights.resize(experts);
  hl.arena.assign(experts, nullptr);
  const auto payload = 2 * hl.gate_bytes + hl.down_bytes;
  for (uint32_t e = 0; e < experts; e++) {
    if (hl.slot_of[e] >= 0) continue;
    auto *p = resident[e] ? piece(payload) : nullptr;
    hl.arena[e] = p;
    hl.weights[e] = hl.view(p);
    hl.stage_of[e] = int32_t(hl.uncached.size());
    hl.uncached.push_back(e);
    hl.pieces.push_back(p);
  }
  // A borrowed VM block can evict into the remaining arena slots; a null slot falls back to disk.
  while (hl.pieces.size() < positions) hl.pieces.push_back(hl.pieces.size() < cap ? piece(payload) : nullptr);
}

// Fill holes from the end, in descending staging order. Several holes can take
// the same survivor in turn. Parallel copies must all read its original piece.
void HostLayer::refill(uint32_t in, int32_t slot, bool cold, std::vector<PieceMove> &moves) {
  auto &map = pending;
  const uint32_t pos = uint32_t(map.stage_of[in]), last = uint32_t(map.uncached.size()) - 1;
  if (pos != last) {
    const uint32_t x = map.uncached[last];
    if (cold) {
      std::swap(map.pieces[pos], map.pieces[last]);
    } else {
      uint8_t *p = map.pieces[pos];
      moves.push_back({p, arena[x], 2 * gate_bytes + down_bytes});
      map.arena[x] = p;
      map.weights[x] = view(p);
    }
    map.stage_of[x] = int32_t(pos);
    map.uncached[pos] = x;
  }
  map.uncached.pop_back();
  map.stage_of[in] = -1;
  map.arena[in] = nullptr;
  map.weights[in] = {};
  map.slot_of[in] = slot;
}

std::array<DiskSpan, 3> HostLayer::spans(uint32_t expert) const {
  if (expert >= slot_of.size()) throw std::out_of_range("invalid cold expert ID");
  auto offsets = matrices;
  for (auto &s : offsets) s.offset += expert * s.bytes;
  return offsets;
}

shared::ExpertTier HostLayer::tier(uint32_t e) const {
  if (slot_of[e] >= 0) return shared::ExpertTier::gpu;
  return arena[e] ? shared::ExpertTier::host : shared::ExpertTier::disk;
}

ExpertWeights HostLayer::view(const uint8_t *p) const {
  if (!p) return {};
  ExpertWeights view{p, p + gate_bytes, p + 2 * gate_bytes, down_parts};
  if (down_parts == 2 && slices[0].rows != slices[1].rows) {
    const auto block = quant_block_values(product.spec().down_type);
    for (uint32_t r = 0; r < 2; ++r) view.down_blocks[r] = uint16_t(slices[r].rows / block);
  }
  return view;
}

ExpertWeights HostLayer::view(const DiskBacking::Lease &lease) const {
  ExpertWeights w{lease.part(0).data(), lease.part(1).data(), lease.part(2).data(), down_parts};
  w.row_major_down = true;
  if (down_parts == 2 && slices[0].rows != slices[1].rows) w.down_parts = 1;
  return w;
}

ExpertWeights HostLayer::miss(uint32_t e) const {
  if (e >= weights.size()) throw std::out_of_range("invalid expert miss");
  if (!weights[e].gate && slot_of[e] >= 0) throw std::logic_error("cached expert in miss list");
  return weights[e];
}

void HostLayer::stage_routed(std::span<const uint32_t> count, std::span<const uint8_t> done, uint32_t cpu_rows,
                             shared::MissLeases reads,
                             const std::function<void(uint32_t, const ExpertWeights &)> &emit) const {
  auto needed = [&](uint32_t e) { return count[e] > cpu_rows && !done[e]; };
  auto parts = [&](uint32_t id) { return spans(id); };
  std::vector<uint32_t> disk;
  for (uint32_t e : uncached)
    if (needed(e) && !weights[e].gate) disk.push_back(e);
  reads.prefetch(disk, parts);
  for (uint32_t e : uncached)
    if (needed(e) && weights[e].gate) emit(e, weights[e]);
  reads.consume(parts, [&](auto ids, const auto &batch, double) {
    for (size_t i = 0; i < ids.size(); ++i) emit(ids[i], view(batch.leases[i]));
  });
}

void HostLayer::pack_cache(uint8_t *dst, uint32_t rank, const ExpertWeights &x) const {
  const auto &s = slices[rank];
  const auto &layout = s.layout;
  const auto gt = layout.gu_type, dt = layout.down_type;
  const uint64_t blocks = bank.inputs / quant_block_values(gt);
  to_runs(gt, {{x.gate, gate_row_bytes, s.first, s.rows, 0, blocks}}, dst);
  to_runs(gt, {{x.up, gate_row_bytes, s.first, s.rows, 0, blocks}}, dst + layout.up_off);
  const auto block = quant_block_values(dt);
  const auto *down = x.row_major_down ? x.down : x.down + s.down0;
  const auto stride = (x.row_major_down ? down_bytes : s.down) / bank.outputs;
  const auto first = x.row_major_down ? s.first / block : 0;
  to_runs(dt, {{down, stride, 0, bank.outputs, first, s.rows / block}}, dst + layout.down_off);
}

void HostLayer::stage(uint8_t *dst, uint32_t rank, const ExpertWeights &expert) const {
  const auto &s = slices[rank];
  const uint64_t offset = s.first * gate_row_bytes, bytes = s.rows * gate_row_bytes;
  std::memcpy(dst, expert.gate + offset, bytes);
  std::memcpy(dst + s.layout.up_off, expert.up + offset, bytes);
  if (!expert.row_major_down || down_parts == 1) {
    std::memcpy(dst + s.layout.down_off, expert.down + s.down0, s.down);
    return;
  }
  const uint64_t row = s.down / bank.outputs;
  for (uint32_t r = 0; r < bank.outputs; ++r)
    std::memcpy(dst + s.layout.down_off + r * row,
                expert.down + r * (down_bytes / bank.outputs) + s.down0 / bank.outputs, row);
}

std::vector<uint64_t> read_routing_profile(const std::string &path, const shared::BankLayout &banks,
                                           bool allow_superset) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read the routing profile " + path);
  return shared::read_layer_profile(f, banks, allow_superset);
}

void pack_experts(DirectReader &reader, Pool &pool, const GgufModel &file, const std::vector<ExpertLayer> &layers,
                  uint32_t width, bool first) {
  // Read the next batch while the CPU packs this one. Cached experts precede arena experts in each layer.
  struct Batch {
    uint32_t l, first, count;
  };
  std::vector<std::vector<uint32_t>> order(layers.size());
  std::vector<Batch> batches;
  constexpr uint32_t kBatch = 64;
  uint64_t per_expert = 0;  // staging bytes of one expert's three matrices, each widened for O_DIRECT
  uint64_t slot_max = 0;
  for (uint32_t l = 0; l < layers.size(); l++) {
    const HostLayer &hl = *layers[l].host;
    for (const auto &rank : layers[l].ranks) slot_max = std::max(slot_max, rank.cache->slot_bytes);
    std::vector<uint32_t> &o = order[l];
    o.resize(layers[l].cached);
    for (uint32_t e = 0; e < hl.slot_of.size(); e++)
      if (hl.slot_of[e] >= 0) o[hl.slot_of[e]] = e;
    if (first)
      for (uint32_t e = 0; e < hl.slot_of.size(); e++)
        if (hl.arena[e]) o.push_back(e);
    for (uint32_t i = 0; i < o.size(); i += kBatch)
      batches.push_back({l, i, std::min<uint32_t>(kBatch, (uint32_t)o.size() - i)});
    per_expert = std::max(per_expert, 2 * ExpertBatch::capacity(hl.gate_bytes) + ExpertBatch::capacity(hl.down_bytes));
  }
  ExpertBatch st[2];
  for (ExpertBatch &x : st) x.buf = aligned_buffer(kBatch * per_expert);
  std::vector<std::vector<uint8_t>> runs(width, std::vector<uint8_t>(kBatch * slot_max));
  auto read = [&](ExpertBatch &x, const Batch &B) {
    const HostLayer &hl = *layers[B.l].host;
    x.read(reader, std::span(order[B.l]).subspan(B.first, B.count),
           {&file.tensor(blk(hl.bank.layer, "ffn_gate_exps.weight")),
            &file.tensor(blk(hl.bank.layer, "ffn_up_exps.weight")),
            &file.tensor(blk(hl.bank.layer, "ffn_down_exps.weight"))}, hl.gate_bytes, hl.down_bytes, per_expert);
  };
  auto place = [&](const ExpertBatch &x, const Batch &B) {
    HostLayer &hl = *layers[B.l].host;
    const auto &ranks = layers[B.l].ranks;
    const uint32_t W = (uint32_t)ranks.size();
    const uint32_t cached = B.first < layers[B.l].cached ? std::min<uint32_t>(B.count, layers[B.l].cached - B.first) : 0;
    pool.run((uint64_t)cached * W + (B.count - cached), [&](uint64_t j) {
      if (j >= (uint64_t)cached * W) {
        const uint32_t i = cached + (uint32_t)(j - (uint64_t)cached * W), e = order[B.l][B.first + i];
        uint8_t *p = hl.arena[e];
        std::memcpy(p, x.at[i].gate, hl.gate_bytes);
        std::memcpy(p + hl.gate_bytes, x.at[i].up, hl.gate_bytes);
        hl.store_down(p + 2 * hl.gate_bytes, x.at[i].down);
        return;
      }
      const uint32_t r = (uint32_t)(j / cached), i = (uint32_t)(j % cached);
      hl.pack_cache(runs[r].data() + i * ranks[r].cache->slot_bytes, r, x.at[i]);
    });
    if (!cached) return;
    for (uint32_t r = 0; r < W; r++) {
      const ExpertCache &L = *ranks[r].cache;
      ranks[r].upload->copy(L.cache + (uint64_t)B.first * L.slot_bytes, runs[r].data(), (uint64_t)cached * L.slot_bytes);
    }
    for (uint32_t r = 0; r < W; r++) ranks[r].upload->synchronize();
  };
  std::thread reading;
  std::exception_ptr failed;
  try {
    if (!batches.empty()) read(st[0], batches[0]);
    for (size_t b = 0; b < batches.size(); b++) {
      if (b + 1 < batches.size())
        reading = std::thread([&, b] {
          try {
            read(st[(b + 1) % 2], batches[b + 1]);
          } catch (...) {
            failed = std::current_exception();
          }
        });
      place(st[b % 2], batches[b]);
      if (reading.joinable()) reading.join();
      if (failed) std::rethrow_exception(failed);
    }
  } catch (...) {
    if (reading.joinable()) reading.join();
    throw;
  }
}

}  // namespace engine::qwen_family
