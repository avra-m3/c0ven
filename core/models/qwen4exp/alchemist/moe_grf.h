// The 256 GRF per thread variant of a decode expert module's name under ALCHEMIST_PREF_ON.
#pragma once

#include <string>

#include "models/qwen4exp/alchemist/pref.h"

namespace engine::alchemist {

inline std::string moe_module_name(std::string name) {
  if (!alchemist_pref_on()) return name;
  name += "_alch";
  return name;
}

}  // namespace engine::alchemist
