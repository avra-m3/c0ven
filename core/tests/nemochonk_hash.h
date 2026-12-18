#pragma once

namespace engine::ze {
class Runtime;
}

namespace engine::nemochonk {
struct Weights;
class Residency;

// Throws on a mismatch. Tier hashes cover raw expert digests in numeric (layer, id) order.
void verify_resident(ze::Runtime &rt, const Weights &weights, Residency &loaded);
}  // namespace engine::nemochonk
