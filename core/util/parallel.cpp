#include "parallel.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <fstream>
#include <set>
#include <string>

namespace engine {

namespace {

// The first CPU of each physical core this process may run on, in CPU order.
std::vector<int> core_cpus() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0) return {};
  std::vector<int> out;
  std::set<std::string> seen;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
    if (!CPU_ISSET(cpu, &set)) continue;
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
    std::string siblings;
    if (!std::getline(f, siblings)) return {};
    if (seen.insert(siblings).second) out.push_back(cpu);
  }
  return out;
}

}  // namespace

Pool::Pool(unsigned workers, bool pin) {
  std::vector<int> cpus = pin ? core_cpus() : std::vector<int>{};
  const bool pinned = cpus.size() > workers;
  try {
    for (unsigned i = 0; i < workers; i++)
      threads_.emplace_back([this, cpu = pinned ? cpus[i + 1] : -1] { work(cpu); });
  } catch (...) {
    stop();
    throw;
  }
}

Pool::~Pool() { stop(); }

void Pool::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto &t : threads_) t.join();
}

void Pool::drain(Job &job) {
  try {
    for (uint64_t i; (i = job.next.fetch_add(1, std::memory_order_relaxed)) < job.n;) job.fn(i);
  } catch (...) {
    job.next.store(job.n, std::memory_order_relaxed);
    std::call_once(job.failed, [&] { job.error = std::current_exception(); });
  }
}

void Pool::work(int cpu) {
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
  uint64_t seen = 0;
  for (;;) {
    Job *job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || (job_ && generation_ != seen); });
      if (stop_) return;
      seen = generation_;
      job = job_;
      job->helpers.fetch_add(1, std::memory_order_relaxed);
    }
    drain(*job);
    job->helpers.fetch_sub(1, std::memory_order_release);
  }
}

void Pool::run(uint64_t n, const std::function<void(uint64_t)> &f) {
  runs_.fetch_add(1, std::memory_order_relaxed);
  if (n <= 1 || threads_.empty()) {
    for (uint64_t i = 0; i < n; ++i) f(i);
    return;
  }
  Job job{f, n};
  {
    std::lock_guard<std::mutex> lk(mu_);
    job_ = &job;
    generation_++;
  }
  // The caller drains the queue too, so at most n - 1 peers can help.
  if (n >= size())
    cv_.notify_all();
  else
    for (uint64_t i = 1; i < n; ++i) cv_.notify_one();
  drain(job);
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (job_ == &job) job_ = nullptr;
  }
  // No new worker can pick up the stack job. Wait even for workers that took no indices.
  while (job.helpers.load(std::memory_order_acquire)) _mm_pause();
  if (job.error) std::rethrow_exception(job.error);
}

}  // namespace engine
