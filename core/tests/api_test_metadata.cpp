// Select the C ABI test's independent token reference and read the actual router width.
#include <cstdio>
#include <exception>

#include "load/gguf.h"
#include "quant.h"

#ifdef TEST_QWEN4
extern "C" int api_test_qwen4_quant(const char *path) {
  try {
    engine::GgufModel model(path);
    if (model.get_string("general.architecture") != "qwen4exp" ||
        model.get_int("qwen4exp.embedding_length") != 2048 || model.get_int("qwen4exp.expert_count") != 256)
      return 0;
    const auto type = model.get_int("general.file_type");
    const auto gate = model.tensor("blk.0.ffn_gate_exps.weight").type;
    if (type == 15 && gate == QT_Q4_K) return 4;
    if (type == 18 && gate == QT_Q6_K) return 6;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s: %s\n", path, e.what());
  }
  return 0;
}
#endif

extern "C" uint32_t api_test_expert_count(const char *path) {
  try {
    engine::GgufModel model(path);
    const auto key = model.get_string("general.architecture") + ".expert_count";
    const int64_t count = model.get_int(key);
    if (count > 0 && count <= UINT32_MAX) return static_cast<uint32_t>(count);
    std::fprintf(stderr, "%s: invalid %s\n", path, key.c_str());
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s: %s\n", path, e.what());
  }
  return 0;
}
