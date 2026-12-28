// The Nano readouts available to a DFlash 2 checkpoint.
#pragma once

#include <stdexcept>
#include <string_view>

#include "models/shared/dflash_loader.h"

namespace engine::nemochonk {

// A shorter causal prefix has the same attention mask as those rows in the trained block.
inline shared::DflashConfig read_dflash(const std::string &dir, std::string_view pattern, uint32_t embd, uint32_t vocab) {
  auto config = shared::read_dflash_config(dir);
  const auto &s = config.shape;
  if (s.embd != embd || s.target_vocab != vocab || s.target_layers != pattern.size() ||
      !config.is_causal || config.mask_token != 999 || config.tap_mode != "readout")
    throw std::runtime_error(dir + ": expected a matching Nano causal DFlash 2 readout with mask 999");
  for (uint32_t layer : config.target_layer_ids)
    if (layer != pattern.size() && (layer > pattern.size() || pattern[layer] != '*'))
      throw std::runtime_error(dir + ": no Nano attention input or final readout at layer " + std::to_string(layer));
  return config;
}

}  // namespace engine::nemochonk
