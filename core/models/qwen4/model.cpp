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

void Model::record_prompt(ze::List &list, Card &card, uint32_t width, uint32_t runs) {
  constexpr PromptRecordLayout layout{.attn_module = "qwen4_35b_attn",
                                      .gdn_module = "qwen4_35b_gdn",
                                      .gdn_chunk_module = nullptr,
                                      .gdn_prompt_cols = Q_GDN_PROMPT_COLS,
                                      .gdn_prompt_gr = Q_GDN_PROMPT_GR,
                                      .df_feat_tile = DF_FEAT_TILE,
                                      .hc_combine_per_stream = false,
                                      .merge_scores = false,
                                      .allow_down_bands = true,
                                      .df_attention_input = true};
  record_prompt_list(list, card, width, runs, layout);
}

}  // namespace engine::qwen4
