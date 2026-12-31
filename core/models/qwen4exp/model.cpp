// qwen4exp model binding, decode and commit list recording.
#include "models/qwen4exp/model.h"
#include "models/shared/qwen-family/decode.h"

namespace engine::qwen4exp {

Model::Model(const std::string &path, const Options &opt) : Runtime(path, opt) {
  initialize(path, {read_shape, shape_mismatches, module, ENGINE_QWEN4EXP_ROUTING_PROFILE, kTap, packet<MissJob>,
                    {.att_slots = Q_ATT_SLOTS, .chunked_gdn = true, .reuse_ple = false}});
}

Model::Model(Model &source, Migration &move) : Runtime(source, move) {
  initialize(source, move, {read_shape, shape_mismatches, module, ENGINE_QWEN4EXP_ROUTING_PROFILE, kTap, packet<MissJob>,
                    {.att_slots = Q_ATT_SLOTS, .chunked_gdn = true, .reuse_ple = false}});
}

std::vector<std::vector<Candidate>> Model::step(const StepIn *rows, uint32_t n, bool window, StepInput input) {
  return step_rows<MissJob, false>(rows, n, window, input);
}

void Model::record_steps(Card &card) {
  const auto combine = kernel_layout::select_hc_combine(lib_->arch(card.dev));
  const DecodeLayout layout{.gdn_parts = GDN_PARTS, .gdn_tiles = 1, .feature_cols = 64,
                            .split_combine = combine == kernel_layout::HcCombineMode::split_pair,
                            .merge_scores = true};
  for (uint32_t W : kStepWidths) {
    record_step(card, layout, W);
    if (W == STEP_MAX_RUN) record_step(card, layout, W, StepVariant::prompt);
  }
  record_commit(card, layout);
}

void Model::record_mtp(Card &card, uint32_t W, uint32_t rest, bool chain) {
  record_mtp_list(card, W, rest, chain, {.batch = STEP_NARROW_ROWS, .module_width = W});
}

void Model::record_prompt(ze::List &list, Card &card, uint32_t width, uint32_t runs) {
  constexpr PromptRecordLayout layout{.attn_module = "qwen4exp_attn",
                                      .gdn_module = "qwen4exp_gdn",
                                      .gdn_chunk_module = "qwen4exp_gdn_chunk",
                                      .gdn_prompt_cols = Q_GDN_PROMPT_COLS,
                                      .gdn_prompt_gr = Q_GDN_PROMPT_GR,
                                      .df_feat_tile = 64,
                                      .hc_combine_per_stream = true,
                                      .merge_scores = true,
                                      .allow_down_bands = false,
                                      .df_attention_input = false};
  record_prompt_list(list, card, width, runs, layout);
}

}  // namespace engine::qwen4exp
