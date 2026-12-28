// Stream batches of Qwen experts into cache slots and the host arena.
#include "models/shared/qwen-family/expert_load.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

#include "load/routing.h"
#include "load/runs.h"
#include "step.h"
#include "models/shared/quant_ops.h"
#include "models/shared/qwen-family/expert_batch.h"
#include "util/parallel.h"

namespace engine::qwen_family {

using model_ops::blk;
using model_ops::write_down;

std::unique_ptr<shared::ExpertResidency> disk_tier(const GgufModel &file, std::span<const uint32_t> host,
                                                    uint32_t layers, uint32_t experts, uint32_t cards, uint32_t used) {
  if (host.size() != layers ||
      std::ranges::any_of(host, [&](uint32_t n) { return n > experts; }))
    throw std::invalid_argument("invalid host expert caps for this model");
  uint64_t max_bytes = 0;
  for (uint32_t l = 0; l < layers; ++l) {
    const auto &g = file.tensor(blk(l, "ffn_gate_exps.weight"));
    const auto &d = file.tensor(blk(l, "ffn_down_exps.weight"));
    max_bytes = std::max(max_bytes, (g.bytes * 2 + d.bytes) / experts);
  }
  constexpr uint64_t page = DirectReader::kAlign;
  const auto stride = ((max_bytes + page - 1) / page + 6) * page;
  const size_t leases = std::max<size_t>(cards, size_t(STEP_MAX_ROWS) * used);
  return std::make_unique<shared::ExpertResidency>(file.files(), leases, 1, stride, nullptr, 1);
}

std::unique_ptr<HostLayer> place_experts(const GgufModel &file, const ExpertPlacement &plan,
                                         std::span<const uint64_t> profile,
                                         const std::function<uint8_t *(uint64_t)> &piece) {
  const auto &[l, experts, embd, ff, width, n, cap, positions, stg_bytes] = plan;
  if (!width || !experts || n > experts || cap > experts) throw std::invalid_argument("invalid expert placement");
  auto hl = std::make_unique<HostLayer>();
  const GgufTensor &g = file.tensor(blk(l, "ffn_gate_exps.weight")), &d = file.tensor(blk(l, "ffn_down_exps.weight"));
  hl->shape = {g.type, d.type, embd, ff};
  hl->slot_of.assign(experts, -1);
  hl->stage_of.assign(experts, -1);
  const auto order = expert_order<uint64_t>(experts, n, l, profile);
  std::vector<bool> resident(experts);
  const uint32_t host = std::min(uint32_t(experts - n), cap);
  const shared::TierCounts tiers{uint32_t(n), host, uint32_t(experts - n - host)};
  for (uint32_t i = 0; i < experts; ++i) {
    const auto tier = tiers.at(i);
    if (tier == shared::ExpertTier::gpu) hl->slot_of[order[i]] = int32_t(i);
    resident[order[i]] = tier == shared::ExpertTier::host;
  }
  const uint64_t eg = g.bytes / experts, ed = d.bytes / experts;  // one expert's matrix
  hl->gate_bytes = eg;
  hl->down_bytes = ed;
  hl->gate_row_bytes = g.row_bytes();
  hl->down_parts = width;
  hl->stg_up_off = shared::align256((uint64_t)(ff / width) * g.row_bytes());
  hl->stg_down_off = 2 * hl->stg_up_off;
  hl->stg_bytes = stg_bytes;
  hl->weights.resize(experts);
  hl->arena.assign(experts, nullptr);
  const auto &u = file.tensor(blk(l, "ffn_up_exps.weight"));
  hl->matrices = {{{g.shard, g.offset, eg}, {u.shard, u.offset, eg}, {d.shard, d.offset, ed}}};
  const auto payload = 2 * eg + ed;
  for (uint32_t e = 0; e < experts; e++) {
    if (hl->slot_of[e] >= 0) continue;
    auto *p = resident[e] ? piece(payload) : nullptr;
    hl->arena[e] = p;
    hl->weights[e] = hl->view(p);
    hl->stage_of[e] = int32_t(hl->uncached.size());
    hl->uncached.push_back(e);
    hl->pieces.push_back(p);
  }
  // A borrowed VM block can evict into the remaining arena slots; a null slot falls back to disk.
  while (hl->pieces.size() < positions) hl->pieces.push_back(hl->pieces.size() < cap ? piece(payload) : nullptr);
  return hl;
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
  return {p, p + gate_bytes, p + 2 * gate_bytes, down_parts};
}

ExpertWeights ExpertLeases::get(const HostLayer &layer, uint32_t e) {
  if (e >= layer.weights.size()) throw std::out_of_range("invalid expert miss");
  if (layer.weights[e].gate) return layer.weights[e];
  if (!storage || layer.slot_of[e] >= 0) throw std::logic_error("no backing for expert miss");
  auto [it, fresh] = held.try_emplace(e);
  auto &lease = it->second;
  if (fresh) lease = storage->backing().acquire(layer.spans(e));
  ExpertWeights w{lease.part(0).data(), lease.part(1).data(), lease.part(2).data(), layer.down_parts};
  w.row_major_down = true;
  return w;
}

void HostLayer::stage(uint8_t *dst, uint32_t rank, const ExpertWeights &expert) const {
  const uint64_t half = gate_bytes / down_parts, part = down_bytes / down_parts;
  std::memcpy(dst, expert.gate + rank * half, half);
  std::memcpy(dst + stg_up_off, expert.up + rank * half, half);
  if (!expert.row_major_down || down_parts == 1) {
    std::memcpy(dst + stg_down_off, expert.down + rank * part, part);
    return;
  }
  const uint64_t row = part / shape.n_embd;
  for (uint32_t r = 0; r < shape.n_embd; ++r)
    std::memcpy(dst + stg_down_off + r * row, expert.down + (r * down_parts + rank) * row, row);
}

// A routing profile (tools/route_profile.cpp): lines "layer expert count", '#' starting a comment line.
std::vector<uint64_t> read_routing_profile(const std::string &path, uint32_t layers, uint32_t experts) {
  std::vector<uint64_t> v((size_t)layers * experts, 0);
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f) throw std::runtime_error("cannot read the routing profile " + path);
  char line[256];
  while (std::fgets(line, sizeof line, f)) {
    if (line[0] == '#') continue;
    unsigned l, e;
    unsigned long long c;
    if (std::sscanf(line, "%u %u %llu", &l, &e, &c) == 3 && l < layers && e < experts) v[(size_t)l * experts + e] = c;
  }
  std::fclose(f);
  return v;
}

void pack_experts(DirectReader &reader, Pool &pool, const GgufModel &file, const std::vector<ExpertLayer> &layers,
                  uint32_t width, uint32_t embedding, bool first) {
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
    slot_max = std::max(slot_max, layers[l].ranks.front().cache->slot_bytes);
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
           {&file.tensor(blk(B.l, "ffn_gate_exps.weight")), &file.tensor(blk(B.l, "ffn_up_exps.weight")),
            &file.tensor(blk(B.l, "ffn_down_exps.weight"))}, hl.gate_bytes, hl.down_bytes, per_expert);
  };
  auto place = [&](const ExpertBatch &x, const Batch &B) {
    HostLayer &hl = *layers[B.l].host;
    const auto &ranks = layers[B.l].ranks;
    const uint32_t W = (uint32_t)ranks.size(), ff = hl.shape.n_ff / W;
    const uint32_t cached = B.first < layers[B.l].cached ? std::min<uint32_t>(B.count, layers[B.l].cached - B.first) : 0;
    const uint32_t gt = hl.shape.gate_type, dt = hl.shape.down_type, dqk = quant_block_values(dt);
    const uint64_t gbpr = embedding / quant_block_values(gt), grb = hl.gate_row_bytes;
    const uint64_t drb = hl.down_bytes / embedding;
    pool.run((uint64_t)cached * W + (B.count - cached), [&](uint64_t j) {
      if (j >= (uint64_t)cached * W) {
        const uint32_t i = cached + (uint32_t)(j - (uint64_t)cached * W), e = order[B.l][B.first + i];
        uint8_t *p = hl.arena[e];
        std::memcpy(p, x.at[i].gate, hl.gate_bytes);
        std::memcpy(p + hl.gate_bytes, x.at[i].up, hl.gate_bytes);
        write_down(p + 2 * hl.gate_bytes, x.at[i].down, embedding, drb, hl.down_parts);
        return;
      }
      const uint32_t r = (uint32_t)(j / cached), i = (uint32_t)(j % cached);
      const ExpertCache &L = *ranks[r].cache;
      const uint32_t f0 = r * ff;
      uint8_t *slot = runs[r].data() + i * L.slot_bytes;
      to_runs(gt, {{x.at[i].gate, grb, f0, ff, 0, gbpr}}, slot);
      to_runs(gt, {{x.at[i].up, grb, f0, ff, 0, gbpr}}, slot + L.up_off);
      to_runs(dt, {{x.at[i].down, drb, 0, embedding, f0 / dqk, ff / dqk}}, slot + L.down_off);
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
