// The 35B model's 128-value PLE rows from a single GGUF, read through O_DIRECT. No GPU or checkpoint.
#include <unistd.h>

#include <array>
#include <filesystem>

#include "gguf.h"
#include "models/qwen4exp/ngram.h"
#include "test_util.h"

using namespace engine;
using namespace engine::qwen4exp;

int main() {
  constexpr uint32_t width = 128, rows = 2 * kNgramHeads;
  ggml_context *ctx = ggml_init({1 << 20, nullptr, false});
  gguf_context *gguf = gguf_init_empty();
  gguf_set_val_u32(gguf, "qwen4exp.embedding_length", kNgramHeads * width);
  gguf_set_val_u32(gguf, "qwen4exp.ple.eos_token_id", 0);
  gguf_set_val_u32(gguf, "qwen4exp.ple.heads_per_ngram", kNgramHeads / 2);
  const uint32_t mult[3] = {1, 3, 5};
  uint32_t vocab[kNgramHeads], offsets[kNgramHeads];
  for (uint32_t i = 0; i < kNgramHeads; i++) vocab[i] = 2, offsets[i] = 2 * i;
  gguf_set_arr_data(gguf, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT32, mult, 3);
  gguf_set_arr_data(gguf, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT32, vocab, kNgramHeads);
  gguf_set_arr_data(gguf, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT32, offsets, kNgramHeads);

  auto *table = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, width, rows);
  ggml_set_name(table, "per_layer_token_embd.weight");
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t x = 0; x < width; x++)
      static_cast<ggml_bf16_t *>(table->data)[r * width + x] = ggml_fp32_to_bf16((int)r - (int)x);
  gguf_add_tensor(gguf, table);

  std::string dir = (std::filesystem::current_path() / "ngram_single_test.XXXXXX").string();
  EXPECT(::mkdtemp(dir.data()), "cannot make a temporary directory");
  const std::string path = dir + "/model.gguf";
  EXPECT(gguf_write_to_file(gguf, path.c_str(), false), "writing %s", path.c_str());
  gguf_free(gguf);
  ggml_free(ctx);
  int status = 0;
  try {
    GgufModel model(path);
    const auto &t = model.tensor("per_layer_token_embd.weight");
    EXPECT(t.shard == 0 && t.offset % t.row_bytes() != 0, "the fixture must put a row across a page boundary");
    Ngram ngram(model, 16, 2);
    std::array<float, width * kNgramHeads> gathered;
    for (uint32_t t = 0; t < 2; t++) {
      ngram.gather(t, 0, 0, gathered.data());
      for (uint32_t h = 0; h < kNgramHeads; h++)
        for (uint32_t x = 0; x < width; x++)
          EXPECT(gathered[h * width + x] == (int)(2 * h + t) - (int)x, "token %u, head %u, value %u", t, h, x);
    }
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find("O_DIRECT") == std::string::npos) throw;
    status = test::skip(e.what());
  }
  std::filesystem::remove_all(dir);
  return status;
}
