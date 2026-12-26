// Tiny shared alignment helper kept independent of GGUF and MoE dispatch headers.
#pragma once

#include <cstdint>

namespace engine::shared {

inline constexpr uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

}  // namespace engine::shared
