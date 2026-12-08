// Pack one card's DFlash projection from BF16 rows to the Q8_0 runs read by matvec.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace engine::qwen4 {

// K is the number of values per row, a multiple of 32. A null cache disables disk caching.
std::vector<uint8_t> df_q8_projection(std::span<const uint16_t> source, uint32_t K, const char *cache);

}  // namespace engine::qwen4
