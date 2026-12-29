// qwen4 model binding, decode and commit list recording.
#include "models/qwen4/model.h"
#include "models/qwen4/factory.h"
#include "models/shared/qwen-family/decode.h"

namespace engine::qwen4 {

std::unique_ptr<engine::Model> open(const std::string &path, const Options &opt) {
  return std::make_unique<Model>(path, opt);
}

Model::Model(const std::string &path, const Options &opt) : Runtime(path, opt) {
  initialize(path, {read_shape, shape_mismatches, module, nullptr, kTap, packet<MissJob>,
                    {.att_slots = Q_ATT_SLOTS, .chunked_gdn = false, .reuse_ple = true}});
}

Model::Model(Model &source, Migration &move) : Runtime(source, move) {
  initialize(source, move, {read_shape, shape_mismatches, module, nullptr, kTap, packet<MissJob>,
                    {.att_slots = Q_ATT_SLOTS, .chunked_gdn = false, .reuse_ple = true}});
}

std::vector<std::vector<Candidate>> Model::step(const StepIn *rows, uint32_t n, bool window, StepInput input) {
  return step_rows<MissJob, true>(rows, n, window, input);
}

void Model::record_steps(Card &card) {
  constexpr DecodeLayout layout{.gdn_parts = GDN_PARTS, .gdn_tiles = GDN_TILES, .feature_cols = DF_FEAT_TILE,
                                .split_combine = false, .merge_scores = false};
  for (uint32_t W : kStepWidths) {
    record_step(card, layout, W);
    if (W >= 4 && opt_.slots >= 4) record_step(card, layout, W, StepVariant::tiled);
    if (W == STEP_MAX_RUN) record_step(card, layout, W, StepVariant::prompt);
  }
  record_commit(card, layout);
}

void Model::record_mtp(Card &card, uint32_t W, uint32_t rest, bool chain) {
  record_mtp_list(card, W, rest, chain, {.batch = STEP_MAX_ROWS, .module_width = std::nullopt});
}

}  // namespace engine::qwen4
