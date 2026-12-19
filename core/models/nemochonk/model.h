// Nano text execution through the engine's model interface.
#pragma once

#include "api/model.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {
std::unique_ptr<Model> open(const SafetensorsSource &source, const Options &opt);

// Offline replay only. Host BF16 target residuals [rows,3,3072] and rows+1 token IDs
// start at position zero. Write products under NANO_TRACE_DIR. Return one list per
// prediction, in order. Reject a context too short for the whole three-step chain.
std::vector<std::vector<Candidate>> replay_draft(const SafetensorsSource &source, const Options &opt,
                                                 const uint16_t *residual, const int32_t *tokens, uint32_t rows);
}
