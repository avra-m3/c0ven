// Single-sequence Nano text execution through the engine's model interface.
#pragma once

#include "api/model.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {
std::unique_ptr<Model> open(const SafetensorsSource &source, const Options &opt);
}
