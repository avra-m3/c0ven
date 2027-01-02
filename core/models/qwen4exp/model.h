// qwen4exp input binding and private command lists.
#pragma once

#include "models/qwen4exp/layout.h"
#include "models/qwen4exp/shape.h"
#include "models/shared/qwen-family/runtime.h"

namespace engine::qwen4exp {

inline constexpr auto kTap = shared::DfFeature::layer_mean;
inline qwen_family::DfConfig read_df_config(const std::string &dir) { return qwen_family::read_df_config(dir, kTap); }

class Model final : public qwen_family::Runtime {
 public:
  Model(const std::string &path, const Options &opt);
  Model(Model &source, Migration &move);
  std::unique_ptr<engine::Model> replace(Migration &move) override { return std::make_unique<Model>(*this, move); }
  using Runtime::step;
  std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool window = false,
                                           StepInput input = StepInput::decode) override;

 private:
  void record_steps(Card &card) override;
  void record_mtp(Card &card, uint32_t width, uint32_t rest, bool chain) override;
  void record_prompt(ze::List &list, Card &card, uint32_t width, uint32_t runs) override;
};

}  // namespace engine::qwen4exp
