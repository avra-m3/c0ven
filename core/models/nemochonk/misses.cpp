#include "models/nemochonk/misses.h"

#include <algorithm>
#include <bit>
#include <future>
#include <stdexcept>
#include <utility>

#include "models/nemochonk/experts.h"
#include "models/nemochonk/router.h"
#include "models/shared/expert_misses.h"

namespace engine::nemochonk {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t width = Router::latent, ranks = Router::used;

double seconds(Clock::duration d) {
  return std::chrono::duration<double>(d).count();
}

}  // namespace

struct Misses::Pending {
  explicit Pending(DiskBacking &backing) : reads(&backing) {}
  std::span<const ResidentExpert> layer;
  std::vector<std::vector<MissJob>> by_id;
  std::vector<uint32_t> host, disk;
  uint32_t rows;
  shared::MissLeases reads;
  MissStats stats;

  auto planes() {
    return [this](uint32_t id) {
      const auto parts = layer[id].reads();
      for (const auto &s : parts) stats.disk_bytes += DirectReader::span(s.offset, s.bytes);
      return parts;
    };
  }

  MissStats run(const Misses &service, const uint16_t *input, float *output) {
    auto &cpu = service.cpu_;
    std::vector<float> x, halves;
    std::vector<CpuExperts::Job> jobs, second_jobs;
    std::vector<size_t> scatter, half_scatter;
    std::vector<uint32_t> token(rows, UINT32_MAX);
    auto compute = [&](std::span<const uint32_t> ids, std::span<const DiskBacking::Lease> leases) {
      const auto begin = Clock::now();
      const bool split = service.split_host_ && leases.empty();
      x.clear();
      jobs.clear();
      second_jobs.clear();
      scatter.clear();
      half_scatter.clear();
      for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        const auto first = split ? layer[id].cpu_weights_half(0, service.parts_)
                                 : layer[id].cpu_weights(leases.empty() ? nullptr : &leases[i]);
        const auto second = split ? layer[id].cpu_weights_half(1, service.parts_) : ExpertWeights{};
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
          jobs.push_back({first, t, 1});
          if (split) {
            const size_t base = 2 * scatter.size();
            (service.other_ ? second_jobs : jobs).push_back({second, t, 1});
            half_scatter.push_back(base);
            if (!service.other_) half_scatter.push_back(base + 1);
          }
          scatter.push_back(size_t(job.row) * ranks + job.rank);
        }
      }
      if (split) {
        halves.resize(2 * scatter.size() * width);
        cpu.compute_many(service.half_, jobs, uint32_t(x.size() / width), x.data(), width, halves.data(), width,
                         half_scatter);
        if (service.other_)
          cpu.compute_many(*service.other_, second_jobs, uint32_t(x.size() / width), x.data(), width,
                           halves.data() + width, width, half_scatter);
        for (size_t i = 0; i < scatter.size(); ++i) {
          const float *a = halves.data() + (2 * i) * width;
          const float *b = a + width;
          float *dst = output + scatter[i] * width;
          for (size_t k = 0; k < width; ++k) dst[k] = a[k] + b[k];
        }
      } else {
        cpu.compute_many(service.whole_, jobs, uint32_t(x.size() / width), x.data(), width, output, width, scatter);
      }
      for (auto slot : scatter) token[slot / ranks] = UINT32_MAX;
      const auto end = Clock::now();
      stats.cpu.push_back({begin, end});
      stats.cpu_seconds += seconds(end - begin);
    };

    if (!host.empty()) compute(host, {});
    if (!disk.empty()) {
      reads.consume(planes(), [&](auto ids, const DiskBacking::Batch &batch, double wait) {
        stats.disk_wait_seconds += wait;
        stats.disk_seconds += batch.seconds;
        stats.disk.push_back({batch.begin, batch.end});
        compute(ids, batch.leases);
      });
    }
    return std::move(stats);
  }
};

Misses::Misses(CpuExperts &cpu, DiskBacking &backing, bool split_host, uint32_t cut)
    : cpu_(cpu), backing_(backing), parts_(split_host, cut),
      whole_(ExpertProduct::relu2(width, Experts::hidden, ExpertOutput::rank_scatter)),
      half_(ExpertProduct::relu2(width, parts_.width(0), ExpertOutput::rank_scatter)), split_host_(split_host) {
  if (split_host && parts_.width(0) != parts_.width(1))
    other_ = std::make_unique<CpuProduct>(ExpertProduct::relu2(width, parts_.width(1), ExpertOutput::rank_scatter));
}
Misses::~Misses() = default;

void Misses::submit(std::span<const ResidentExpert> layer, std::span<const MissJob> jobs, uint32_t rows) {
  if (pending_) throw std::logic_error("Nano misses already submitted");
  if (jobs.size() > UINT32_MAX) throw std::invalid_argument("too many Nano misses");
  auto p = std::make_unique<Pending>(backing_);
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
  if (!p->disk.empty()) p->reads.prefetch(p->disk, p->planes());
  pending_ = std::move(p);
}

void Misses::cancel() noexcept {
  // Destroying the pending batch joins the reader even when the projection failed first.
  pending_.reset();
}

MissStats Misses::compute(const uint16_t *input, float *output) {
  if (!pending_ || !input || !output) throw std::logic_error("invalid Nano miss service");
  auto work = std::move(pending_);
  return work->run(*this, input, output);
}

Completion<MissStats> Misses::execute(const uint16_t *input, float *output) {
  if (!pending_) throw std::logic_error("Nano misses not submitted");
  if (pending_->host.empty() && pending_->disk.empty()) {
    pending_.reset();
    std::promise<MissStats> ready;
    ready.set_value(MissStats{});
    return Completion<MissStats>(ready.get_future());
  }
  if (!input || !output) throw std::invalid_argument("missing Nano host buffers");
  return worker_.submit([this, work = std::move(pending_), input, output]() mutable {
    // Join any outstanding prefetch before publishing a CPU exception to the caller.
    auto p = std::move(work);
    return p->run(*this, input, output);
  });
}

}  // namespace engine::nemochonk
