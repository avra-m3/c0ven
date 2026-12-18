#pragma once

#include <filesystem>

namespace engine::ze {
class Runtime;
}

namespace engine::nemochonk {
struct Weights;
class Residency;

// Throws on a mismatch. Tier hashes cover raw expert digests in numeric (layer, id) order.
void verify_resident(ze::Runtime &rt, const Weights &weights, Residency &loaded);
void verify_projections(ze::Runtime &rt, const Weights &weights, Residency &loaded, const std::filesystem::path &file);
}  // namespace engine::nemochonk
