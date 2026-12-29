#include "models/nemochonk/staging.h"
#include "models/nemochonk/submission.h"

#include <algorithm>
#include <stdexcept>

namespace engine::nemochonk {
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
}  // namespace

void measure_prefetch(MoeTimes &t, std::array<MissStats::Interval, 2> copies, MissStats::Interval compute) {
  // Count simultaneous DMA once. A single worker may also copy both halves serially.
  if (copies[1].begin < copies[0].begin) std::swap(copies[0], copies[1]);
  copies[1].begin = std::max(copies[1].begin, copies[0].end);
  t.copy_ms = t.overlap_ms = 0;
  for (auto copy : copies) {
    t.copy_ms += std::max(0., ms(copy.end - copy.begin));
    t.overlap_ms += std::max(0., ms(std::min(copy.end, compute.end) - std::max(copy.begin, compute.begin)));
  }
}

Staging::Staging(StageBuffers &first, DiskBacking &reader, std::span<const ResidentExpert> layer,
                 std::span<const MissJob> jobs, MoeTimes &times, StageBuffers *second)
    : buffers{&first, second}, cards(second ? 2 : 1), backing(reader), t(times) {
  std::vector<std::vector<MissJob>> groups(layer.size());
  for (auto j : jobs) groups[j.expert].push_back(j);
  const size_t disk_limit = StageBuffers::disk_limit(backing.capacity());
  size_t first_disk_batch = SIZE_MAX;
  // Arena copies can start while the first disk batch is in flight. Keep host and disk
  // batches separate so host batches use full StageBuffers::half while disk respects reader capacity.
  for (auto tier : {Tier::host, Tier::disk}) {
    const size_t limit = tier == Tier::host ? StageBuffers::half : disk_limit;
    bool started = false;
    for (const auto &e : layer) {
      if (e.tier != tier || groups[e.id].empty()) continue;
      if (!started || batches.back().experts.size() == limit) {
        batches.emplace_back();
        started = true;
        if (tier == Tier::disk && first_disk_batch == SIZE_MAX) first_disk_batch = batches.size() - 1;
      }
      auto &batch = batches.back();
      const auto pos = uint32_t(batch.experts.size());
      batch.experts.push_back(&e);
      for (auto j : groups[e.id]) batch.jobs.push_back({j.row, e.id, pos, j.rank});
      ++(tier == Tier::host ? t.staged_host : t.staged_disk);
    }
  }
  for (uint32_t c = 0; c < cards; ++c)
    if (2 * batches.size() > buffers[c]->events.size()) throw std::invalid_argument("too many Nano staging batches");
  t.stage_batches = uint32_t(batches.size());
  t.copy_bytes = (t.staged_host + t.staged_disk) * Experts::slot_bytes;
  if (t.staged_disk) {
    if (backing.capacity() < 2) throw std::invalid_argument("insufficient Nano reader slots");
    prefetch(first_disk_batch);
  }
}

void Staging::prefetch(size_t index) {
  std::vector<std::vector<DiskSpan>> requests;
  for (auto *e : batches[index].experts) {
    if (e->tier != Tier::disk) continue;
    requests.emplace_back(e->reads().begin(), e->reads().end());
    for (auto s : e->reads()) t.disk_bytes += DirectReader::span(s.offset, s.bytes);
  }
  reads = backing.prefetch(std::move(requests));
}

void Staging::record(ze::List &list, Experts &gpu, uint32_t rows, const uint16_t *input, float *output,
                     size_t first_job, uint32_t index) {
  if (index >= cards) throw std::invalid_argument("invalid Nano staging index");
  auto &b = *buffers[index];
  for (uint32_t i = 0; i < t.stage_batches; ++i) {
    ZE_CHECK(zeEventHostReset(b.events[2 * i]));
    ZE_CHECK(zeEventHostReset(b.events[2 * i + 1]));
    auto *ticks = b.ticks + 3 * i;
    list.timestamp(ticks);
    list.wait({b.events[2 * i]});
    list.timestamp(ticks + 1);
    list.barrier();
    gpu.record(list, slot(index, i), rows, batches[i].jobs, input, output, false, first_job);
    first_job += batches[i].jobs.size();
    list.barrier();
    list.timestamp(ticks + 2);
    list.signal(b.events[2 * i + 1]);
  }
}

void Staging::upload(size_t batch, size_t pos, const DiskBacking::Lease *lease) {
  const auto &e = *batches[batch].experts[pos];
  const auto parts = buffers[0]->parts;
  if (!lease) {
    for (uint32_t c = 0; c < cards; ++c)
      buffers[c]->copy.copy(slot(c, batch) + pos * parts.bytes(c), e.data + parts.offset(c), parts.bytes(c));
    return;
  }
  const auto w = e.cpu_weights(lease);
  const uint8_t *planes[] = {w.gate, w.gate_scales, w.down, w.down_scales};
  for (uint32_t c = 0; c < cards; ++c) {
    auto &copy = buffers[c]->copy;
    auto *dst = slot(c, batch) + pos * parts.bytes(c);
    for (size_t p = 0; p < e.spans.size(); ++p) {
      const auto full = e.plane(*lease, p).size();
      const auto bytes = parts.part(full, c);
      if (cards == 2 && p >= 2) {
        // Both W2 planes keep all latent rows, each with its local packed blocks.
        const auto pitch = bytes / Router::latent;
        copy.copy_rows(dst, pitch, planes[p] + parts.start(full / Router::latent, c),
                       full / Router::latent, pitch, Router::latent);
      } else {
        copy.copy(dst, planes[p] + parts.start(full, c), bytes);
      }
      dst += bytes;
    }
  }
}

void Staging::run(ze::List &list, const ze::Card &card, ze::List *second, const ze::EventPool *events) {
  if (bool(second) != (cards == 2)) throw std::invalid_argument("wrong Nano staging list count");
  auto compute = [&](uint32_t c) -> ze::List & { return c ? *second : list; };
  auto transfer = [&](uint32_t c) -> ze::List & { return buffers[c]->copy; };
  std::vector<MissStats::Interval> disk, copies;
  // As in Qwen fetch_experts, the copy list fills alternating halves. The host
  // signals staged only after the copy engine has released its source planes.
  const auto launch = Clock::now();
  uint32_t signalled = 0;
  auto feed = [&] {
    for (uint32_t i = 0; i < t.stage_batches; ++i) {
      if (i >= 2)
        for (uint32_t c = 0; c < cards; ++c)
          ZE_CHECK(zeEventHostSynchronize(buffers[c]->events[2 * (i - 2) + 1], 60'000'000'000ull));
      const auto &experts = batches[i].experts;
      size_t j = 0;
      auto copy = [&](auto append) {
        const auto start = Clock::now();
        try {
          append();
        } catch (...) {
          drain_lists(cards, transfer);
          throw;
        }
        drain_lists(cards, transfer);
        const auto end = Clock::now();
        copies.push_back({start, end});
        t.copy_ms += ms(end - start);
      };
      if (experts.front()->tier == Tier::host) {
        copy([&] {
          for (; j < experts.size() && experts[j]->tier == Tier::host; ++j) upload(i, j);
        });
      }
      if (j < experts.size()) {
        const bool pending = !reads.ready();
        const auto wait = Clock::now();
        auto batch = reads.get();
        if (pending) t.wait_ms += ms(Clock::now() - wait);
        disk.push_back({batch.begin, batch.end});
        t.read_ms += 1000 * batch.seconds;
        // Five leases remain live through copy completion. The other five can read ahead.
        if (i + 1 < t.stage_batches) prefetch(i + 1);
        copy([&] {
          for (const auto &lease : batch.leases) upload(i, j++, &lease);
        });
      }
      for (uint32_t c = 0; c < cards; ++c) {
        ZE_CHECK(zeEventHostSignal(buffers[c]->events[2 * i]));
        ++signalled;
      }
    }
  };
  submit_lists(events, cards, compute, feed, [&](uint32_t submitted) {
    bool ok = true;
    for (uint32_t j = signalled; j < t.stage_batches * cards; ++j)
      if (j % cards < submitted && zeEventHostSignal(buffers[j % cards]->events[2 * (j / cards)]) != ZE_RESULT_SUCCESS)
        ok = false;
    return ok;
  });
  drain_lists(cards, compute);
  const auto join = Clock::now();
  auto elapsed = [&](uint64_t a, uint64_t z) { return 1000. * ((z - a) & card.timestamp_mask) / card.timer_hz; };
  for (uint32_t k = 0; k < t.stage_batches; ++k) {
    const auto *ticks = buffers[0]->ticks + 3 * k;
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
