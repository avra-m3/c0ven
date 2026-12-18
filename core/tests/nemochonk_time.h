// Common B60 measurement protocol for Nano and Qwen expert products.
#pragma once

#include <functional>
#include <vector>

#include "ze/ze.h"

namespace engine::nemochonk {
double time_product(ze::Runtime &rt, uint32_t tokens, const std::function<void(ze::List &)> &launch);
void bench_qwen(ze::Runtime &rt, const std::vector<uint32_t> &routes, uint32_t tokens);
}
