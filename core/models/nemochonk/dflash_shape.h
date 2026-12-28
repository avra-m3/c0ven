// Nano DFlash 2 kernel geometry, shared with the list recorder. See dflash.h for target readout positions.
#pragma once

#define DF_EMBD 3072
#define DF_LAYERS 5
#define DF_FEAT (DF_LAYERS * DF_EMBD)
#define DF_H 16
#define DF_KV 2
#define DF_D 128
#define DF_FF 6144
#define DF_GROUP 16
#define DF_KP (4 * DF_EMBD / DF_GROUP)
#define DF_WINDOW 2048
#define DF_ATTN_HEADS 4
#define DF_SPLIT 64
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)
#define DF_PART (DF_D + 2)
#define DF_RING (DF_SPLITS * DF_SPLIT)
#define DF_ROPE_BASE 10000.0f
#define DF_EPS 1e-6f

#ifdef __cplusplus
#include <algorithm>

#include "models/nemochonk/dflash.h"
#include "models/shared/dflash_loader.h"

namespace engine::nemochonk {

inline constexpr shared::DflashShape nano_dflash{
    DF_LAYERS, DF_EMBD, DF_H, DF_KV, DF_D, DF_FF, DF_GROUP, 2, DF_WINDOW, DF_ROPE_BASE, 16, DF_EPS, 262144, 72};
static_assert(Dflash::window == DF_WINDOW && Dflash::taps.size() == DF_LAYERS);
static_assert(STEP_MAX_RUN <= nano_dflash.block_size && DF_RING >= DF_WINDOW + STEP_MAX_RUN);

// A shorter causal prefix has exactly the same attention mask as those rows in the trained block.
inline shared::DflashConfig read_dflash(const std::string &dir) {
  auto config = shared::read_dflash_config(dir, nano_dflash);
  if (!config.is_causal || config.mask_token != 999 || config.tap_mode != "readout" ||
      !std::ranges::equal(config.target_layer_ids, Dflash::taps))
    throw std::runtime_error(dir + ": expected Nano causal DFlash 2, mask 999 and readouts [5,21,39,57,72]");
  return config;
}

}  // namespace engine::nemochonk
#endif
