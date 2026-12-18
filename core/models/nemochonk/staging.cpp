#include "models/nemochonk/staging.h"

#include <algorithm>
#include <stdexcept>

namespace engine::nemochonk {
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
}  // namespace

Staging::Staging(StageBuffers &buffers, DiskBacking &reader, std::span<const ResidentExpert> layer,
                 std::span<const MissJob> jobs, MoeTimes &times)
    : b(buffers), backing(reader), t(times) {
  if (backing.capacity() < 2 * b.half) throw std::invalid_argument("insufficient Nano reader slots");
  std::vector<std::vector<MissJob>> groups(layer.size());
  for (auto j : jobs) groups[j.expert].push_back(j);
  // Arena copies can start while the first disk batch is in flight. A mixed half
  // has its disk experts last, in the same order as the leases.
  for (auto tier : {Tier::host, Tier::disk}) {
    for (const auto &e : layer) {
      if (e.tier != tier || groups[e.id].empty()) continue;
      if (batches.empty() || batches.back().experts.size() == b.half) batches.emplace_back();
      auto &batch = batches.back();
      const auto pos = uint32_t(batch.experts.size());
      batch.experts.push_back(&e);
      for (auto j : groups[e.id]) batch.jobs.push_back({j.row, e.id, pos, j.rank});
      ++(tier == Tier::host ? t.staged_host : t.staged_disk);
    }
  }
  t.stage_batches = uint32_t(batches.size());
  t.copy_bytes = (t.staged_host + t.staged_disk) * Experts::slot_bytes;
  if (t.staged_disk) prefetch(t.staged_host / b.half);
}

void Staging::prefetch(size_t index) {
  std::vector<std::vector<DiskSpan>> requests;
  for (auto *e : batches[index].experts) {
    if (e->tier != Tier::disk) continue;
    requests.emplace_back(e->spans.begin(), e->spans.end());
    for (auto s : e->spans) t.disk_bytes += DirectReader::span(s.offset, s.bytes);
  }
  reads = backing.prefetch(std::move(requests));
}

void Staging::record(ze::List &list, Experts &gpu, uint32_t rows, const uint16_t *input, float *output,
                     size_t first_job) {
  for (uint32_t i = 0; i < t.stage_batches; ++i) {
    ZE_CHECK(zeEventHostReset(b.events[2 * i]));
    ZE_CHECK(zeEventHostReset(b.events[2 * i + 1]));
    auto *ticks = b.ticks + 3 * i;
    list.timestamp(ticks);
    list.wait({b.events[2 * i]});
    list.timestamp(ticks + 1);
    list.barrier();
    gpu.record(list, slot(i), rows, batches[i].jobs, input, output, false, first_job);
    first_job += batches[i].jobs.size();
    list.barrier();
    list.timestamp(ticks + 2);
    list.signal(b.events[2 * i + 1]);
  }
}

void Staging::run(ze::List &list, const ze::Card &card) {
  std::vector<MissStats::Interval> disk, copies;
  // As in Qwen fetch_experts, the copy list fills alternating halves. The host
  // signals staged only after the copy engine has released its source planes.
  const auto launch = Clock::now();
  list.execute();
  uint32_t i = 0;
  try {
    for (; i < t.stage_batches; ++i) {
      if (i >= 2) ZE_CHECK(zeEventHostSynchronize(b.events[2 * (i - 2) + 1], 60'000'000'000ull));
      const auto &experts = batches[i].experts;
      auto *dst = slot(i);
      size_t j = 0;
      auto copy = [&](auto append) {
        const auto start = Clock::now();
        try {
          append();
        } catch (...) {
          b.copy.synchronize();
          throw;
        }
        b.copy.synchronize();
        const auto end = Clock::now();
        copies.push_back({start, end});
        t.copy_ms += ms(end - start);
      };
      if (experts.front()->tier == Tier::host) {
        copy([&] {
          for (; j < experts.size() && experts[j]->tier == Tier::host; ++j) {
            b.copy.copy(dst, experts[j]->data, Experts::slot_bytes);
            dst += Experts::slot_bytes;
          }
        });
      }
      if (j < experts.size()) {
        const bool pending = reads.wait_for(Clock::duration::zero()) != std::future_status::ready;
        const auto wait = Clock::now();
        auto batch = reads.get();
        if (pending) t.wait_ms += ms(Clock::now() - wait);
        disk.push_back({batch.begin, batch.end});
        t.read_ms += 1000 * batch.seconds;
        // Five leases remain live through copy completion. The other five can read ahead.
        if (i + 1 < t.stage_batches) prefetch(i + 1);
        copy([&] {
          for (const auto &lease : batch.leases) {
            for (size_t part = 0; part < experts[j]->spans.size(); ++part) {
              const auto plane = lease.part(part);
              b.copy.copy(dst, plane.data(), plane.size());
              dst += plane.size();
            }
            ++j;
          }
        });
      }
      ZE_CHECK(zeEventHostSignal(b.events[2 * i]));
    }
  } catch (...) {
    // Unblock the remaining waits before propagating the error. Discard all products.
    for (; i < t.stage_batches; ++i) zeEventHostSignal(b.events[2 * i]);
    list.synchronize();
    throw;
  }
  list.synchronize();
  const auto join = Clock::now();
  auto elapsed = [&](uint64_t a, uint64_t z) { return 1000. * ((z - a) & card.timestamp_mask) / card.timer_hz; };
  for (uint32_t k = 0; k < t.stage_batches; ++k) {
    const auto *ticks = b.ticks + 3 * k;
    t.stage_wait_ms += elapsed(ticks[0], ticks[1]);
    t.staged_gpu_ms += elapsed(ticks[1], ticks[2]);
  }
  for (auto r : disk) {
    t.read_overlap_ms += std::max(0., ms(std::min(r.end, join) - std::max(r.begin, launch)));
    for (auto c : copies)
      t.read_copy_overlap_ms += std::max(0., ms(std::min(r.end, c.end) - std::max(r.begin, c.begin)));
  }
  t.overlap_ms = t.read_overlap_ms + t.copy_ms - t.read_copy_overlap_ms;
}

}  // namespace engine::nemochonk
