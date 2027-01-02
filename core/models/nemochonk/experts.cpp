#include "models/nemochonk/experts.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/nemochonk/router.h"
#include "models/nemochonk/rows.h"
#include "moe_tile.h"
#include "quant.h"
#include "step/width.h"

namespace engine::nemochonk {
namespace {

constexpr uint32_t width = Router::latent, ranks = Router::used, chunk_rows = 512;

// Each chunk has a count, one assignment per job and at most one group or tile per job.
constexpr size_t metadata(size_t jobs) {
  return sizeof(uint32_t) + jobs * (sizeof(uint32_t) + std::max(sizeof(MoeGroup), sizeof(MoeTile)));
}

}  // namespace

struct Experts::Scratch {
  struct Free {
    ze::Runtime &rt;
    void operator()(uint8_t *p) const noexcept { rt.release(p, "Nano expert scratch"); }
  };

  ze::Library &lib;
  uint32_t card, max_rows, capacity, local_hidden;
  uint64_t slot_stride;
  std::unique_ptr<uint8_t, Free> host, device;

  void fused_tiles(ze::List &list, const uint8_t *cache, const void *tiles, const uint32_t *num, uint32_t count,
                   const uint32_t *asg, const void *packed, float *output) {
    // W1 stores its activated FP16 rows in the FP32 scratch. W2 scatters directly to the original ranks.
    auto *hidden_rows = device.get();
    list.launch(lib.get(card, "moe_mxfp4", "moe_mxfp4_w1_act"),
                {cache, slot_stride, uint64_t(0), tiles, num, local_hidden, width, packed, hidden_rows},
                local_hidden / 128, count, 1, 128);
    list.launch(lib.get(card, "moe_mxfp4", "moe_mxfp4_w2_scatter"),
                {cache, slot_stride, slot_stride / 2, tiles, num, width, local_hidden, hidden_rows, asg, output},
                width / 128, count, 1, 128);
  }

  void decode(ze::List &list, const uint8_t *cache, uint32_t rows, const void *groups, const uint32_t *num,
              uint32_t count, uint32_t largest, const uint16_t *input, float *output) {
    auto *packed_in = device.get();
    auto *packed_h = device.get() + capacity * local_hidden * sizeof(float);
    const uint32_t in_blocks = width / 32u, in_stride = width + width / 8u;
    const uint32_t h_blocks = local_hidden / 32u, h_stride = local_hidden + local_hidden / 8u;
    list.launch(lib.get(card, "moe_mxfp4", "moe_quantize_bf16_a8"),
                {input, width, rows, packed_in}, (rows * in_blocks + 3u) / 4u, 1, 1, 64);
    const void *grids = nullptr;
    const uint32_t local_wg = 16u * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, largest);
    const auto mod = "moe_mxfp4_g" + std::to_string(largest);
    list.launch(lib.get(card, mod, "moe_w1_act_a8"),
                {cache, slot_stride, groups, num, local_hidden, in_blocks, uint64_t(0),
                 packed_in, width, in_stride, ranks, packed_h, grids},
                local_hidden / MOE_WG_ROWS, count, 1, local_wg);
    list.launch(lib.get(card, mod, "moe_down_g"),
                {cache, slot_stride, groups, num, width, h_blocks, slot_stride / 2,
                 packed_h, local_hidden, h_stride, output, grids},
                width / MOE_WG_ROWS, count, 1, local_wg);
  }

  // The list consumes each host slice later, but can reuse the same device space in order.
  Scratch(ze::Runtime &rt, ze::Library &library, uint32_t id, uint32_t rows, ExpertPartition parts)
      : lib(library), card(id), max_rows(rows), capacity(std::min(rows, chunk_rows) * ranks),
        local_hidden(parts.width(id)), slot_stride(parts.bytes(id)),
        host(static_cast<uint8_t *>(rt.alloc_host(metadata(1) * rows * ranks)), Free{rt}),
        device(static_cast<uint8_t *>(rt.alloc_device(
            id, capacity * local_hidden * (sizeof(float) + sizeof(uint16_t)) + metadata(capacity))), Free{rt}) {}
};

Experts::Experts(ze::Runtime &rt, ze::Library &lib, uint32_t card, uint32_t max_rows, bool split, uint32_t cut) {
  if (!max_rows || max_rows > UINT32_MAX / ranks) throw std::invalid_argument("invalid Nano expert capacity");
  scratch_ = std::make_unique<Scratch>(rt, lib, card, max_rows, ExpertPartition(split, cut));
}

Experts::~Experts() = default;

void Experts::record_draft(ze::List &list, const uint8_t *cache, uint32_t rows, const uint32_t *slots,
                           const int32_t *ids, const uint16_t *input, float *output, uint8_t *mask) {
  auto &s = *scratch_;
  if (!rows || rows > s.capacity / ranks || list.card() != s.card)
    throw std::invalid_argument("invalid Nano draft batch");
  const uint32_t n = rows * ranks;
  auto *packed = s.device.get() + s.capacity * s.local_hidden * sizeof(float);
  auto *num = reinterpret_cast<uint32_t *>(packed + s.capacity * s.local_hidden * sizeof(uint16_t));
  auto *asg = num + 1;
  auto *tiles = asg + n;
  list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_draft_tiles"),
              {ids, slots, n, mask, num, asg, tiles}, (n + 127) / 128, 1, 1, 128);
  list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_gather_bf16"),
              {input, asg, ranks, width, packed}, width / 256, n, 1, 64);
  s.fused_tiles(list, cache, tiles, num, n, asg, packed, output);
}

void Experts::record_decode(ze::List &list, const uint8_t *cache, uint32_t rows, const uint32_t *slots, const int32_t *ids,
                            const uint16_t *input, float *output, uint8_t *mask, uint32_t *request) {
  auto &s = *scratch_;
  if (!rows || rows > kRows || rows > s.capacity / ranks || list.card() != s.card)
    throw std::invalid_argument("invalid Nano decode batch");
  auto *num = reinterpret_cast<uint32_t *>(s.device.get() + s.capacity * s.local_hidden *
                                                              (sizeof(float) + sizeof(uint16_t)));
  auto *asg = num + 1;
  const uint32_t n = rows * ranks, width_limit = std::min(4u, step_width(rows));
  auto *groups = asg + n;
  list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_decode_groups"),
              {ids, slots, Router::experts, n, mask, request, num, asg, groups, width_limit}, 1, 1, 1, 128);
  if (!cache) return;
  s.decode(list, cache, rows, groups, num, n, width_limit, input, output);
}

void Experts::record(ze::List &list, const uint8_t *cache, uint32_t rows, std::span<const Job> jobs,
                     const uint16_t *input, float *output, bool decode, size_t first_job) {
  auto &s = *scratch_;
  if (list.card() != s.card || rows > s.max_rows || first_job > rows * ranks || jobs.size() > rows * ranks - first_job)
    throw std::invalid_argument("invalid Nano expert batch");
  if (jobs.empty()) return;
  if (!cache || !input || !output) throw std::invalid_argument("missing Nano expert buffer");
  std::vector<bool> seen(rows * ranks);
  for (auto j : jobs) {
    if (j.row >= rows || j.rank >= ranks || j.expert >= Router::experts || j.slot >= Router::experts ||
        seen[j.row * ranks + j.rank])
      throw std::invalid_argument("invalid Nano expert assignment");
    seen[j.row * ranks + j.rank] = true;
  }
  std::vector<Job> sorted(jobs.begin(), jobs.end());
  std::sort(sorted.begin(), sorted.end(), [decode](Job a, Job b) {
    if (decode && a.row / chunk_rows != b.row / chunk_rows) return a.row < b.row;
    return a.slot < b.slot;
  });

  auto *packed = s.device.get() + s.capacity * s.local_hidden * sizeof(float);
  auto *num = reinterpret_cast<uint32_t *>(packed + s.capacity * s.local_hidden * sizeof(uint16_t));
  auto *asg = num + 1;
  // Even a one-job batch fits its count and record in one stride.
  auto *host = s.host.get() + metadata(1) * first_job;
  const auto total = uint32_t(sorted.size());
  for (uint32_t first = 0; first < total;) {
    const uint32_t row0 = decode ? sorted[first].row / chunk_rows * chunk_rows : 0;
    const uint32_t live = std::min(chunk_rows, rows - row0);
    uint32_t n = std::min(s.capacity, total - first);
    if (decode) {
      n = 1;
      while (first + n < total && sorted[first + n].row < row0 + live) ++n;
    }
    auto *ids = reinterpret_cast<uint32_t *>(host) + 1;
    auto *records = reinterpret_cast<uint8_t *>(ids + n);
    uint32_t count = 0, largest = 0;
    const uint32_t limit = decode ? 4 : MOE_TILE;
    for (uint32_t i = 0; i < n;) {
      auto j = sorted[first + i];
      uint32_t start = i;
      while (i < n && i - start < limit && sorted[first + i].slot == j.slot) {
        const auto &job = sorted[first + i];
        ids[i++] = (job.row - row0) * ranks + job.rank;
      }
      const auto size = i - start;
      if (decode) {
        MoeGroup g{int32_t(j.slot), size, {}};
        for (uint32_t t = 0; t < size; ++t) g.asg[t] = ids[start + t];
        largest = std::max(largest, size);
        std::memcpy(records + count * sizeof(g), &g, sizeof(g));
      } else {
        MoeTile tile{j.expert, j.slot, start, size};
        std::memcpy(records + count * sizeof(tile), &tile, sizeof(tile));
      }
      ++count;
    }
    std::memcpy(host, &count, sizeof(count));
    list.copy(num, host, (n + 1) * sizeof(uint32_t) + count * (decode ? sizeof(MoeGroup) : sizeof(MoeTile)));
    auto *batch = asg + n;
    if (decode) {
      s.decode(list, cache, live, batch, num, count, largest, input + size_t(row0) * width,
               output + size_t(row0) * ranks * width);
    } else {
      list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_gather_bf16"),
                  {input, asg, ranks, width, packed}, width / 256, n, 1, 64);
      s.fused_tiles(list, cache, batch, num, count, asg, packed, output);
    }
    first += n;
    host += metadata(n);
  }
}

}  // namespace engine::nemochonk
