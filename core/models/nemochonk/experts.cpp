#include "models/nemochonk/experts.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/nemochonk/router.h"
#include "moe_tile.h"
#include "quant.h"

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
                {input, asg, ranks, width, uint32_t(decode), src}, width / 128, n, 1, 128);

    auto product = [&](uint32_t out, uint32_t k, uint64_t offset) {
      if (!decode) {
        list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_mxfp4_t"),
                    {cache, s.slot_stride, offset, batch, num, out, k, packed, fp}, out / 64, count, 1, 64);
        return;
      }
      // Both projections are single matrices. The gate/up kernel would also apply SwiGLU.
      const uint32_t blocks = k / 32, stride = k + k / 8;
      list.launch(s.lib.get(s.card, "common", "quantize_a8"), {fp, k, k, n, packed}, n * blocks / 4, 1, 1, 64);
      const void *grids = nullptr;  // MXFP4's table is part of the kernel.
      list.launch(s.lib.get(s.card, "moe_mxfp4_g" + std::to_string(largest), "moe_down_g"),
                  {cache, s.slot_stride, batch, num, out, blocks, offset, packed, k, stride, fp, grids},
                  out / MOE_WG_ROWS, count, 1, 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, largest));
    };
    product(s.local_hidden, width, 0);
    list.launch(s.lib.get(s.card, "ffn_bf16", "ffn_activate"), {fp, src, decode ? 0u : 1u},
                n * s.local_hidden / 128, 1, 1, 128);
    product(width, s.local_hidden, s.slot_stride / 2);
    list.launch(s.lib.get(s.card, "moe_mxfp4", "moe_scatter_f32"), {fp, asg, width, output}, width / 128, n, 1, 128);
    first += n;
    host += metadata(n);
  }
}

}  // namespace engine::nemochonk
