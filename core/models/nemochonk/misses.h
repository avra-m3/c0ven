// Host and disk experts for one Nano route.
#pragma once

#include <chrono>
#include <memory>
#include <span>
#include <vector>

#include "models/nemochonk/residency.h"
#include "util/serial.h"

namespace engine::nemochonk {

struct MissJob {
  uint32_t row, expert, rank;
};

struct MissStats {
  struct Interval {
    std::chrono::steady_clock::time_point begin, end;
  };
  uint64_t disk_bytes = 0;  // aligned read spans
  uint64_t disk_experts = 0, host_experts = 0;  // distinct IDs
  double disk_seconds = 0, disk_wait_seconds = 0, cpu_seconds = 0;
  std::vector<Interval> disk, cpu;  // prefetch batches and CPU products; may overlap
};

class Misses {
 public:
  // Exclusive use of two separate pools (CPU and backing's reader) through completion.
  Misses(CpuExperts &cpu, DiskBacking &backing, bool split_host = false, uint32_t cut = 0);
  ~Misses();

  // One layer indexed by expert ID. Starts the first reads before the activations arrive.
  // Copies the jobs. Keep the layer and its weights stable through completion.
  void submit(std::span<const ResidentExpert> layer, std::span<const MissJob> jobs, uint32_t rows);
  // Abandon a submission before execute or compute. Join any reads and release their leases.
  void cancel() noexcept;

  // Host BF16 [rows,768] to unweighted float [rows,10,768]. Writes only submitted ranks.
  // Keep buffers alive and get the result (or read error) before the next submit.
  Completion<MissStats> execute(const uint16_t *input, float *output);
  // Same buffers as execute. The caller services an already submitted GPU step.
  MissStats compute(const uint16_t *input, float *output);

 private:
  struct Pending;
  CpuExperts &cpu_;
  DiskBacking &backing_;
  const ExpertPartition parts_;
  const CpuProduct whole_, half_;
  std::unique_ptr<CpuProduct> other_;
  bool split_host_ = false;
  std::unique_ptr<Pending> pending_;
  SerialWorker<MissStats> worker_;
};

}  // namespace engine::nemochonk
