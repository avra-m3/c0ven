#include "models/nemochonk/experts.h"

#include <algorithm>
#include <cstdio>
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
    void operator()(uint8_t *p) const noexcept {
      try {
        rt.free(p);
      } catch (const std::exception &e) {
        std::fprintf(stderr, "engine: Nano expert scratch release: %s\n", e.what());
      }
    }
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

  void decode_product(ze::List &list, const uint8_t *cache, const void *groups, const uint32_t *num,
                      uint32_t n, uint32_t count, uint32_t largest, uint32_t out, uint32_t k,
                      uint64_t offset, float *output, bool clear = false) {
    auto *fp = reinterpret_cast<float *>(device.get());
    auto *packed = device.get() + capacity * local_hidden * sizeof(float);
    const uint32_t blocks = k / 32, stride = k + k / 8;
    list.launch(lib.get(card, "common_r8", "quantize_a8"), {fp, k, k, n, packed}, n * blocks / 4, 1, 1, 64);
    // Dynamic dispatch skips missed ranks. The activation and next quantization still span all ranks.
    if (clear) {
      const uint32_t zero = 0;
      list.fill(output, &zero, sizeof(zero), n * out * sizeof(float));
    }
    const void *grids = nullptr;  // MXFP4's table is part of the kernel.
    list.launch(lib.get(card, "moe_mxfp4_g" + std::to_string(largest), "moe_down_g"),
                {cache, slot_stride, groups, num, out, blocks, offset, packed, k, stride, output, grids},
                out / MOE_WG_ROWS, count, 1, 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, largest));
  }

  // The list consumes each host slice later, but can reuse the same device space in order.
  Scratch(ze::Runtime &rt, ze::Library &library, uint32_t id, uint32_t rows, uint32_t parts)
      : lib(library), card(id), max_rows(rows), capacity(std::min(rows, chunk_rows) * ranks),
        local_hidden(hidden / parts), slot_stride(slot_bytes / parts),
        host(static_cast<uint8_t *>(rt.alloc_host(metadata(1) * rows * ranks)), Free{rt}),
        device(static_cast<uint8_t *>(rt.alloc_device(
            id, capacity * local_hidden * (sizeof(float) + sizeof(uint16_t)) + metadata(capacity))), Free{rt}) {}
};

Experts::Experts(ze::Runtime &rt, ze::Library &lib, uint32_t card, uint32_t max_rows, bool split) {
  if (!max_rows || max_rows > UINT32_MAX / ranks) throw std::invalid_argument("invalid Nano expert capacity");
  scratch_ = std::make_unique<Scratch>(rt, lib, card, max_rows, split ? 2 : 1);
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
              {input, asg, ranks, width, 0u, packed}, width / 256, n, 1, 64);
  s.fused_tiles(list, cache, tiles, num, n, asg, packed, output);
}

void Experts::record_decode(ze::List &list, const uint8_t *cache, uint32_t rows, const uint32_t *slots, const int32_t *ids,
                            const uint16_t *input, float *output, uint8_t *mask, uint32_t *request) {
  auto &s = *scratch_;
  if (!rows || rows > kRows || rows > s.capacity / ranks || list.card() != s.card)
    throw std::invalid_argument("invalid Nano decode batch");
  auto *packed_in = s.device.get();
  auto *packed_h = s.device.get() + s.capacity * s.local_hidden * sizeof(float);
  auto *num = reinterpret_cast<uint32_t *>(s.device.get() + s.capacity * s.local_hidden *
                                                              (sizeof(float) + sizeof(uint16_t)));
  auto *asg = num + 1;
  const uint32_t n = rows * ranks, width_limit = std::min(4u, step_width(rows));
  auto *groups = asg + n;
  list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_decode_groups"),
              {ids, slots, Router::experts, n, mask, request, num, asg, groups, width_limit}, 1, 1, 1, 128);
  if (!cache) return;
  const uint32_t in_blocks = width / 32u, in_stride = width + width / 8u;
  const uint32_t h_blocks = s.local_hidden / 32u, h_stride = s.local_hidden + s.local_hidden / 8u;
  list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_quantize_bf16_a8"),
              {input, width, rows, packed_in}, (rows * in_blocks + 3u) / 4u, 1, 1, 64);
  const void *grids = nullptr;
  const uint32_t local_wg = 16u * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, width_limit);
  const auto mod = "moe_mxfp4_g" + std::to_string(width_limit);
  list.launch(s.lib.get(s.card, mod, "moe_w1_act_a8"),
              {cache, s.slot_stride, groups, num, s.local_hidden, in_blocks, uint64_t(0),
               packed_in, width, in_stride, ranks, packed_h, grids},
              s.local_hidden / MOE_WG_ROWS, n, 1, local_wg);
  list.launch(s.lib.get(s.card, mod, "moe_down_g"),
              {cache, s.slot_stride, groups, num, width, h_blocks, s.slot_stride / 2,
               packed_h, s.local_hidden, h_stride, output, grids},
              width / MOE_WG_ROWS, n, 1, local_wg);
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
  std::sort(sorted.begin(), sorted.end(), [](Job a, Job b) { return a.slot < b.slot; });

  // Both products read FP16 or A8 and write FP32. W2 can overwrite W1 once its input is packed.
  auto *fp = reinterpret_cast<float *>(s.device.get());
  auto *packed = s.device.get() + s.capacity * s.local_hidden * sizeof(float);
  auto *num = reinterpret_cast<uint32_t *>(packed + s.capacity * s.local_hidden * sizeof(uint16_t));
  auto *asg = num + 1;
  // Even a one-job batch fits its count and record in one stride.
  auto *host = s.host.get() + metadata(1) * first_job;
  const auto total = uint32_t(sorted.size());
  for (uint32_t first = 0; first < total;) {
    const auto n = std::min(s.capacity, total - first);
    auto *ids = reinterpret_cast<uint32_t *>(host) + 1;
    auto *records = reinterpret_cast<uint8_t *>(ids + n);
    uint32_t count = 0, largest = 0;
    const uint32_t limit = decode ? 4 : MOE_TILE;
    for (uint32_t i = 0; i < n;) {
      auto j = sorted[first + i];
      uint32_t start = i;
      while (i < n && i - start < limit && sorted[first + i].slot == j.slot) {
        const auto &job = sorted[first + i];
        ids[i++] = job.row * ranks + job.rank;
      }
      const auto size = i - start;
      if (decode) {
        MoeGroup g{int32_t(j.slot), size, {}};
        for (uint32_t t = 0; t < size; ++t) g.asg[t] = start + t;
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
    void *src = decode ? static_cast<void *>(fp) : packed;
    list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_gather_bf16"),
                {input, asg, ranks, width, uint32_t(decode), src}, width / 256, n, 1, 64);

    if (!decode && (s.local_hidden % 128 == 0) && (width % 128 == 0)) {
      s.fused_tiles(list, cache, batch, num, count, asg, packed, output);
    } else {
      auto product = [&](uint32_t out, uint32_t k, uint64_t offset) {
        if (!decode) {
          list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_mxfp4_t"),
                      {cache, s.slot_stride, offset, batch, num, out, k, packed, fp}, out / 64, count, 1, 64);
          return;
        }
        // Both projections are single matrices. The gate/up kernel would also apply SwiGLU.
        s.decode_product(list, cache, batch, num, n, count, largest, out, k, offset, fp);
      };
      product(s.local_hidden, width, 0);
      if ((n * s.local_hidden) % 512 == 0)
        list.launch(s.lib.get(s.card, "ffn_bf16", "ffn_activate4"), {fp, src, decode ? 0u : 1u},
                    n * s.local_hidden / 512, 1, 1, 128);
      else
        list.launch(s.lib.get(s.card, "ffn_bf16", "ffn_activate"), {fp, src, decode ? 0u : 1u},
                    n * s.local_hidden / 128, 1, 1, 128);
      product(width, s.local_hidden, s.slot_stride / 2);
      list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_scatter_f32"), {fp, asg, width, output}, width / 128, n, 1, 128);
    }
    first += n;
    host += metadata(n);
  }
}

}  // namespace engine::nemochonk
