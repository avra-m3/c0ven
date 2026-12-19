// Nano text execution through the engine's model interface.
#pragma once

#include "api/model.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {
std::unique_ptr<Model> open(const SafetensorsSource &source, const Options &opt);

// Offline target verification on two cards. Requires the draft placement and its
// eight snapshot rows. Call step(window=true) with forced tokens, then commit_runs.
std::unique_ptr<Model> open_verifier(const SafetensorsSource &source, const Options &opt);
// Offline readback of committed K/V replicas and striped index keys, without page slack.
std::vector<uint8_t> target_cells(Model &model, uint32_t slot);

// Offline replay only. Host BF16 target residuals [rows,3,3072] and rows+1 token IDs
// start at position zero. Write products under NANO_TRACE_DIR. Return one list per
// prediction, in order. Reject a context too short for the whole three-step chain.
std::vector<std::vector<Candidate>> replay_draft(const SafetensorsSource &source, const Options &opt,
                                                 const uint16_t *residual, const int32_t *tokens, uint32_t rows);
}
