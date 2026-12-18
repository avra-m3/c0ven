// The GGUF reader against the IQ3_S file's census (docs/model/tensors-IQ3_S.tsv), and the
// O_DIRECT reader (load/direct.h) against the mapping: a tensor whole, an expert's slice, and the end of a shard.
#include <cstring>

#include "load/direct.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "load/split.h"
#include "quant.h"
#include "test_util.h"

#include <cstring>
#include <vector>

int main() {
  std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  engine::GgufModel m(path);
  EXPECT(m.files().size() == 2, "expected 2 shards, found %zu", m.files().size());
  EXPECT(m.tensors().size() == 1224, "expected 1,224 tensors, found %zu", m.tensors().size());
  EXPECT(m.get_string("general.architecture") == "qwen4exp", "architecture");
  EXPECT(m.get_int("qwen4exp.block_count") == 48, "block_count");
  EXPECT(m.get_int("qwen4exp.embedding_length") == 2560, "embedding_length");
  EXPECT(m.get_int("qwen4exp.expert_count") == 512, "expert_count");
  EXPECT(m.get_ints("qwen4exp.ple.head_vocab_sizes").size() == 16, "ple.head_vocab_sizes");
  EXPECT(m.get_ints("qwen4exp.ple.layer_multipliers")[0] == 23703573157769LL, "ple multiplier 0");

  const auto &out = m.tensor("output.weight");
  EXPECT(out.type == QT_Q6_K && out.shape[0] == 2560 && out.shape[1] == 248320, "output.weight shape");
  EXPECT(out.shard == 0 && out.offset == 11024384 && out.bytes == 521472000, "output.weight placement");
  const auto &ng = m.tensor("per_layer_token_embd.weight");
  EXPECT(ng.shard == 1 && ng.offset == 192 && ng.bytes == 28800138240ULL, "n-gram table placement");
  const auto &ex = m.tensor("blk.0.ffn_down_exps.weight");
  EXPECT(ex.shape.size() == 3 && ex.shape[0] == 640 && ex.shape[1] == 2560 && ex.shape[2] == 512, "expert shape");

  // Releasing one expert's range of a tensor (a swap's read) leaves its bytes readable and the same.
  {
    const uint64_t ed = ex.bytes / 512, off = 3 * ed;
    std::vector<uint8_t> before(ex.data + off, ex.data + off + ed);
    m.release(ex, off, ed);
    EXPECT(std::memcmp(before.data(), ex.data + off, ed) == 0, "expert 3 of blk.0.ffn_down_exps changed after release");
  }

  uint64_t total = 0;
  const engine::GgufTensor *last = nullptr;  // the tensor that ends shard 0
  for (auto &[name, t] : m.tensors()) {
    total += t.bytes;
    if (t.shard == 0 && (!last || t.offset > last->offset)) last = &t;
  }
  EXPECT(total == 83606638080ULL, "total tensor bytes %llu", (unsigned long long)total);

  engine::DirectReader reader(m.files());
  auto same = [&](const engine::GgufTensor &t, uint64_t off, uint64_t bytes, bool whole) {
    auto buf = engine::aligned_buffer(engine::DirectReader::span(t.offset + off, bytes));
    const uint8_t *p = whole ? reader.read(t.shard, t.offset + off, bytes, buf.get())
                             : reader.read_one(t.shard, t.offset + off, bytes, buf.get());
    bool ok = std::memcmp(p, t.data + off, bytes) == 0;
    m.release(t);
    return ok;
  };
  const auto &qkv = m.tensor("blk.0.attn_qkv.weight");
  // Compare ordered gathers with the original shard offsets, including one
  // down expert, where a column is a packed block rather than a scalar.
  for (const char *name : {"blk.0.ssm_alpha.weight", "blk.0.ssm_conv1d.weight", "blk.0.ffn_down_exps.weight"}) {
    const auto &t = m.tensor(name);
    const auto rows = t.shape[1], stride = t.row_bytes(), block = uint64_t(quant_block_bytes(t.type));
    const auto *src = t.data + (t.shape.size() == 3 ? 7 * rows * stride : 0);
    for (uint64_t c : {0, 1}) {
      const bool down = &t == &ex;
      const uint64_t width = down ? stride / 2 : stride;
      engine::split::Ranges rr, cols;
      if (down) {
        rr = {{0, rows}};
        cols = {{c * width, width}};
        EXPECT(width * rows == engine::runs_bytes(t.type, rows * (320 / quant_block_values(t.type))),
               "down slot size");
      } else {
        for (uint64_t r = 0; r < rows; r += 16) rr.emplace_back(r + c * 8, 8);
      }
      std::vector<uint8_t> got(rows * stride / 2);
      engine::split::gather(got, {src, rows * stride}, stride, rr, cols, block);
      for (uint64_t i = 0; i < got.size() / width; ++i) {
        const auto offset = down ? i * stride + c * width : (16 * (i / 8) + c * 8 + i % 8) * stride;
        EXPECT(!std::memcmp(got.data() + i * width, src + offset, width), "%s gather", name);
      }
    }
  }
  for (const engine::split::Ranges &bad : {engine::split::Ranges{{UINT64_MAX, 2}}, {{0, 1}}, {{2, UINT64_MAX}}}) {
    try {
      engine::split::gather_bytes(16, 8, {{0, 2}}, bad, 2);
      EXPECT(false, "accepted invalid split");
    } catch (const std::invalid_argument &) {
    }
  }
  EXPECT(same(qkv, 0, qkv.bytes, true), "blk.0.attn_qkv.weight read with O_DIRECT differs from the mapping");
  const uint64_t ed = ex.bytes / 512;
  EXPECT(same(ex, 7 * ed, ed, false), "expert 7 of blk.0.ffn_down_exps.weight differs");
  EXPECT(same(*last, last->bytes - 1000, 1000, true), "the end of %s differs", last->name.c_str());
  std::printf("PASS: 1,224 tensors, %llu bytes; O_DIRECT reads equal the mapping\n", (unsigned long long)total);
  return 0;
}
