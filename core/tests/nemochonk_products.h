// Consume the loaded checkpoint, then benchmark one staged layer without other layers occupying VRAM.
#pragma once

#include <filesystem>

#include "models/nemochonk/residency.h"

namespace engine::nemochonk {
void products(ze::Runtime &rt, std::unique_ptr<Residency> load, const std::filesystem::path &out);
}
