// The shared Qwen prompt event layout, indexed by Model::pev.
#pragma once

#include <cstdint>

namespace engine::qwen_family::prompt_events {

constexpr uint32_t kEx = 0, kStaged = 1, kFree = 2, kNgram = 3, kIdx = 4, kMix = 5, kLast = 6, kRouted = 7, kXg = 8,
                   kCpu = 9, kHand = 10, kKvFlushReady = 11, kKvFlushDone = 12, kKvShortCells = 13, kKvShortReady = 14;

}  // namespace engine::qwen_family::prompt_events
