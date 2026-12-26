// Qwen GGUF reads during inference. Decode rows use their own pool; only expert readers wait.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <span>

#include "load/direct.h"
#include "load/gguf.h"

namespace engine::qwen_family {

class ReadPriority {
 public:
  // One caller owns the n-gram cache and dispatches a batch of misses at a time.
  template <class F>
  void decode(F read) {
    struct Wake {
      std::atomic<bool> &active;
      ~Wake() {
        active.store(false);
        active.notify_all();
      }
    } wake{active_};
    active_.store(true);
    read();
  }

  void wait() const { active_.wait(true); }

 private:
  std::atomic<bool> active_{false};
};

struct ExpertRead {
  std::array<const GgufTensor *, 3> tensors;  // gate, up, down
  uint32_t expert, down_parts;
  uint8_t *piece;
};

class SwapReads {
 public:
  explicit SwapReads(const std::vector<std::string> &paths) : reader_(paths, kWorkers) {}

  // One batch at a time. While the engine runs, leave workers for the incoming experts.
  // A blocking KV claim has already joined that batch and has no incoming experts.
  enum class Mode { background, blocking };
  void run(std::span<const ExpertRead> reads, const ReadPriority &priority, Mode mode,
           uint64_t jobs = 0, const std::function<void(uint64_t)> &pack = {});

 private:
  static constexpr unsigned kWorkers = 4;
  struct Buffer {
    AlignedBuffer data;
    uint64_t bytes = 0;
  };
  std::array<Buffer, kWorkers> buffers_;
  DirectReader reader_;
};

}  // namespace engine::qwen_family
