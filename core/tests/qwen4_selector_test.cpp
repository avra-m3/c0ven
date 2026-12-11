// Sparse BF16 weights with different predecessor and successor rows expose a transposed or unconditioned score.
#include "cpu/features.h"
#include "ggml-cpu.h"
#include "models/qwen4/model.h"
#include "test_util.h"

using engine::Candidate;
using engine::qwen4::DfSelector;

int main() {
  if (const std::string missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  ggml_cpu_init();
  DfSelector s;
  constexpr size_t r = DfSelector::rank;
  s.projection.resize(r * DF_EMBD);
  s.predecessor.resize(3 * r);
  s.successor.resize(3 * r);
  auto word = [](float v) { return ggml_fp32_to_bf16(v).bits; };
  s.projection[1] = word(2);
  s.projection[(r - 1) * DF_EMBD + DF_EMBD - 1] = word(1);
  s.predecessor[0] = word(1);
  s.predecessor[2 * r - 1] = word(-2);
  s.successor[r] = word(2);
  s.successor[3 * r - 1] = word(1);
  std::array<float, DF_EMBD> h{};
  h[1] = 1.5f;
  h.back() = -4;
  const std::vector<Candidate> unary{{2, 1}, {1, 0}};
  auto first = unary;
  s.score(h.data(), 0, first);
  EXPECT(first[0].token == 1 && first[0].logit == 6 && first[1].logit == 1, "anchor edge");
  auto next = unary;
  s.score(h.data(), first[0].token, next);
  EXPECT(next[0].token == 2 && next[0].logit == 9 && next[1].logit == 0, "sampled predecessor edge");
  return 0;
}
