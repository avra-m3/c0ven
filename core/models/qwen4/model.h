// qwen4 input binding and private command lists.
#pragma once

#include "models/qwen4/layout.h"
#include "models/qwen4/mtp_shape.h"
#include "models/shared/qwen-family/runtime.h"

namespace engine::qwen4 {

inline constexpr auto kTap = shared::DfFeature::attention_input;
inline qwen_family::DfConfig read_df_config(const std::string &dir) { return qwen_family::read_df_config(dir, kTap); }

class Model final : public qwen_family::Runtime {
 public:
  Model(const std::string &path, const Options &opt);
  using Runtime::step;
  std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool window = false,
                                           StepInput input = StepInput::decode) override;

 private:
  void record_steps(Card &card) override;
  void record_mtp(Card &card, uint32_t width, uint32_t rest, bool chain) override;
  void load_prompt(Card &card) override;
  void record_prompt(ze::List &list, Card &card, uint32_t width, uint32_t runs) override;
  void record(Card &card, uint32_t width, bool kvs = true, bool head = true, bool tiled_gdn = false);
  void record_commit(Card &card);
};

}  // namespace engine::qwen4
