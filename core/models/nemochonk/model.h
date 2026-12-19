// Nano text execution through the engine's model interface.
#pragma once

#include "api/model.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {
std::unique_ptr<Model> open(const SafetensorsSource &source, const Options &opt);

// Offline target verification on two cards. Requires the draft placement and its
// eight snapshot rows. Map pages after each reset, including a private final
// prefix page. Call step(window=true), commit_runs and then mtp_catchup with
// the actual shifted tokens. Only the last committed row per slot may predict.
std::unique_ptr<Model> open_verifier(const SafetensorsSource &source, const Options &opt);
// Offline readback of committed K/V replicas and striped index keys, without page slack.
std::vector<uint8_t> target_cells(Model &model, uint32_t slot);
// Valid shifted pairs only, excluding provisional feedback and page slack.
std::vector<uint8_t> draft_cells(Model &model, uint32_t slot);

// Offline replay only. Host BF16 target residuals [rows,3,3072] and rows+1 token IDs
// start at position zero. Write products under NANO_TRACE_DIR. Return one list per
// prediction, in order. Reject a context too short for the whole three-step chain.
std::vector<std::vector<Candidate>> replay_draft(const SafetensorsSource &source, const Options &opt,
                                                 const uint16_t *residual, const int32_t *tokens, uint32_t rows);
// Same replay on a verifier's mapped slot zero. Overwrites its draft pages.
// Return both replicas and the index through the first prediction in cells.
std::vector<std::vector<Candidate>> replay_draft(Model &model, const uint16_t *residual, const int32_t *tokens,
                                                 uint32_t rows, std::vector<uint8_t> &cells);
}
