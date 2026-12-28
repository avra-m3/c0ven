#include "models/nemochonk/misses.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>

#include "quant.h"

namespace engine::nemochonk {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t width = 768, ranks = 10;
constexpr ExpertShape shape{QT_MXFP4, QT_MXFP4, width, 4096};
constexpr ExpertShape half_shape{QT_MXFP4, QT_MXFP4, width, 2048};

double seconds(Clock::duration d) {
  return std::chrono::duration<double>(d).count();
}

}  // namespace

struct Misses::Pending {
  std::span<const ResidentExpert> layer;
  std::vector<std::vector<MissJob>> by_id;
  std::vector<uint32_t> host, disk;
  uint32_t rows;
  size_t batch_size;
  std::future<DiskBacking::Batch> reads;
  MissStats stats;

  void prefetch(DiskBacking &backing, size_t first) {
    std::vector<std::vector<DiskSpan>> requests;
    for (size_t i = first; i < std::min(first + batch_size, disk.size()); ++i) {
      const auto parts = layer[disk[i]].reads();
      requests.emplace_back(parts.begin(), parts.end());
      for (const auto &s : parts) stats.disk_bytes += DirectReader::span(s.offset, s.bytes);
    }
    reads = backing.prefetch(std::move(requests));
  }

  MissStats run(CpuExperts &cpu, DiskBacking &backing, const uint16_t *input, float *output, bool split_host) {
    std::vector<float> x, halves;
    std::vector<CpuExperts::Job> jobs;
    std::vector<size_t> scatter, half_scatter;
    std::vector<uint32_t> token(rows, UINT32_MAX);
    auto compute = [&](std::span<const uint32_t> ids, std::span<const DiskBacking::Lease> leases) {
      const auto begin = Clock::now();
      const bool split = split_host && leases.empty();
      x.clear();
      jobs.clear();
      scatter.clear();
      half_scatter.clear();
      for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        if (split) {
          const auto w0 = layer[id].cpu_weights_half(0), w1 = layer[id].cpu_weights_half(1);
          for (const auto &job : by_id[id]) {
            auto &t = token[job.row];
            if (t == UINT32_MAX) {
              t = uint32_t(x.size() / width);
              const auto *src = input + size_t(job.row) * width;
              x.resize(x.size() + width);
              for (size_t k = 0; k < width; ++k)
                x[size_t(t) * width + k] = std::bit_cast<float>(uint32_t(src[k]) << 16);
            }
            const size_t base = 2 * scatter.size();
            jobs.push_back({w0, t, 1});
            jobs.push_back({w1, t, 1});
            half_scatter.push_back(base);
            half_scatter.push_back(base + 1);
            scatter.push_back(size_t(job.row) * ranks + job.rank);
          }
          continue;
        }
        const auto weights = layer[id].cpu_weights(leases.empty() ? nullptr : &leases[i]);
        for (const auto &job : by_id[id]) {
          // Quantize a row once per batch, even when several of its ranks missed.
          auto &t = token[job.row];
          if (t == UINT32_MAX) {
            t = uint32_t(x.size() / width);
            const auto *src = input + size_t(job.row) * width;
            x.resize(x.size() + width);
            for (size_t k = 0; k < width; ++k)
              x[size_t(t) * width + k] = std::bit_cast<float>(uint32_t(src[k]) << 16);
          }
          jobs.push_back({weights, t, 1});
          scatter.push_back(size_t(job.row) * ranks + job.rank);
        }
      }
      if (split) {
        halves.resize(2 * scatter.size() * width);
        cpu.compute_many(half_shape, jobs, uint32_t(x.size() / width), x.data(), width, halves.data(), width,
                         half_scatter);
        for (size_t i = 0; i < scatter.size(); ++i) {
          const float *a = halves.data() + (2 * i) * width;
          const float *b = a + width;
          float *dst = output + scatter[i] * width;
          for (size_t k = 0; k < width; ++k) dst[k] = a[k] + b[k];
        }
      } else {
        cpu.compute_many(shape, jobs, uint32_t(x.size() / width), x.data(), width, output, width, scatter);
      }
      for (auto slot : scatter) token[slot / ranks] = UINT32_MAX;
      const auto end = Clock::now();
      stats.cpu.push_back({begin, end});
      stats.cpu_seconds += seconds(end - begin);
    };

    if (!host.empty()) compute(host, {});
    for (size_t first = 0; first < disk.size();) {
      const bool pending = reads.wait_for(Clock::duration::zero()) != std::future_status::ready;
      const auto wait = Clock::now();
      auto batch = reads.get();
      if (pending) stats.disk_wait_seconds += seconds(Clock::now() - wait);
      stats.disk_seconds += batch.seconds;
      stats.disk.push_back({batch.begin, batch.end});
      const auto ids = std::span(disk).subspan(first, batch.leases.size());
      first += ids.size();
      // The next read uses free slots. This batch owns its planes until the CPU pool joins.
      if (first < disk.size() && backing.capacity() > 1) prefetch(backing, first);
      compute(ids, batch.leases);
      if (first < disk.size() && backing.capacity() == 1) {
        batch.leases.clear();
        prefetch(backing, first);
      }
    }
    return std::move(stats);
  }
};

Misses::Misses(CpuExperts &cpu, DiskBacking &backing, bool split_host)
    : cpu_(cpu), backing_(backing), split_host_(split_host) {}
Misses::~Misses() = default;

void Misses::submit(std::span<const ResidentExpert> layer, std::span<const MissJob> jobs, uint32_t rows) {
  if (pending_) throw std::logic_error("Nano misses already submitted");
  if (jobs.size() > UINT32_MAX) throw std::invalid_argument("too many Nano misses");
  auto p = std::make_unique<Pending>();
  p->layer = layer;
  p->rows = rows;
  p->by_id.resize(layer.size());
  std::vector<uint16_t> seen(rows);
  for (const auto &job : jobs) {
    if (job.row >= rows || job.rank >= ranks || job.expert >= layer.size() ||
        layer[job.expert].id != job.expert || layer[job.expert].tier == Tier::gpu ||
        (seen[job.row] & (1u << job.rank)))
      throw std::invalid_argument("invalid Nano miss or duplicate output rank");
    seen[job.row] |= 1u << job.rank;
    auto &group = p->by_id[job.expert];
    if (group.empty()) {
      auto &ids = layer[job.expert].tier == Tier::disk ? p->disk : p->host;
      ids.push_back(job.expert);
    }
    group.push_back(job);
  }
  p->stats.host_experts = p->host.size();
  p->stats.disk_experts = p->disk.size();
  if (!p->disk.empty()) {
    // A decode fits in one read. Longer prompts alternate two sets of staging slots.
    const auto slots = backing_.capacity();
    p->batch_size = p->disk.size() <= slots ? slots : std::max<size_t>(1, slots / 2);
    p->prefetch(backing_, 0);
  }
  pending_ = std::move(p);
}

void Misses::cancel() noexcept {
  // Pending owns the only future from DiskBacking's std::launch::async.
  // Its destruction joins the reader even when the projection failed first.
  pending_.reset();
}

MissStats Misses::compute(const uint16_t *input, float *output) {
  if (!pending_ || !input || !output) throw std::logic_error("invalid Nano miss service");
  auto work = std::move(pending_);
  return work->run(cpu_, backing_, input, output, split_host_);
}

std::future<MissStats> Misses::execute(const uint16_t *input, float *output) {
  if (!pending_) throw std::logic_error("Nano misses not submitted");
  if (pending_->host.empty() && pending_->disk.empty()) {
    pending_.reset();
    std::promise<MissStats> ready;
    ready.set_value(MissStats{});
    return ready.get_future();
  }
  if (!input || !output) throw std::invalid_argument("missing Nano host buffers");
  return std::async(std::launch::async, [work = std::move(pending_), &cpu = cpu_, &backing = backing_,
                                        input, output, split_host = split_host_]() mutable {
    // Join any outstanding prefetch before publishing a CPU exception to the caller.
    auto p = std::move(work);
    return p->run(cpu, backing, input, output, split_host);
  });
}

}  // namespace engine::nemochonk
