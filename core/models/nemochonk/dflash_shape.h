// The Nano readouts available to a DFlash 2 checkpoint.
#pragma once

#include <stdexcept>
#include <string_view>

#include "models/shared/dflash_loader.h"

namespace engine::nemochonk {

inline shared::DflashConfig read_dflash(const std::string &dir, std::string_view pattern, uint32_t embd, uint32_t vocab) {
  auto config = shared::read_dflash_config(dir);
  const auto &s = config.shape;
  if (s.embd != embd || s.target_vocab != vocab || s.target_layers != pattern.size() ||
      uint32_t(config.mask_token) >= vocab || config.tap_mode != "readout")
    throw std::runtime_error(dir + ": expected a matching Nano DFlash 2 readout and a valid mask token");
  for (uint32_t layer : config.target_layer_ids)
    if (layer != pattern.size() && (layer > pattern.size() || pattern[layer] != '*'))
      throw std::runtime_error(dir + ": no Nano attention input or final readout at layer " + std::to_string(layer));
  return config;
}

}  // namespace engine::nemochonk
