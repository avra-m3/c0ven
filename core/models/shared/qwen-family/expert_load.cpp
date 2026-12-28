// Stream batches of Qwen experts into cache slots and the host arena.
#include "models/shared/qwen-family/expert_load.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

#include "load/runs.h"
#include "models/shared/quant_ops.h"
#include "models/shared/qwen-family/expert_batch.h"
#include "util/parallel.h"

namespace engine::qwen_family {

using model_ops::blk;
using model_ops::write_down;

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
        if (hl.slot_of[e] < 0) o.push_back(e);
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
