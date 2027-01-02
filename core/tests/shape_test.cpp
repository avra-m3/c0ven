// Level 1 (docs/TESTING.md): read_shape and shape_mismatches on metadata and a tensor table built here. No card and no
// model file.
#include <cstdio>
#include <string>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "models/qwen4exp/shape.h"
#include "qwen_shape_fixture.h"

using engine::qwen4exp::read_shape;
using engine::qwen4exp::shape_mismatches;
using engine::qwen4exp::module;

constexpr QwenFile file{
    .layers = 48, .value_heads = 48, .ff = 640, .experts = 512,
    .context = 262144, .ple_input = 160, .packed = false,
    .read = read_shape, .check = shape_mismatches,
};

int main() {
  const Meta good = file.metadata();
  const Tensors tensors = file.tensors(file.experts);
  EXPECT(file.mismatches(good, tensors).empty(), "a file of this build's shape: '%s'",
         file.mismatches(good, tensors).at(0).c_str());

  // ISTA-DASLab's Coder: half the experts, in the metadata and the tensors alike.
  {
    Meta m = good;
    m["qwen4exp.expert_count"] = (int64_t)256;
    EXPECT(file.mismatches(m, file.tensors(256)).empty(), "a file of 256 experts");
    for (const int64_t n : {10, 128, 383, 513, 1025}) {
      m["qwen4exp.expert_count"] = n;
      EXPECT(file.mismatches(m, file.tensors(n)).empty(), "runtime router width");
      EXPECT(module("", n) == "qwen4exp", "the generic module's name");
    }
    m["qwen4exp.expert_count"] = (int64_t)9;
    EXPECT(names(file.mismatches(m, file.tensors(9)), "below expert_used_count"), "too few experts");
    m["qwen4exp.expert_count"] = (int64_t)UINT32_MAX;
    EXPECT(names(file.mismatches(m, file.tensors(UINT32_MAX)), "expert_count is too large"), "oversized maps");
    EXPECT(module("", 512) == "qwen4exp", "the 512 module's name");
    EXPECT(module("prompt", 256) == "qwen4exp_prompt_e256", "the 256 module's name");
  }

  // Metadata that does not describe the tensors.
  {
    const auto bad = file.mismatches(good, file.tensors(256));
    EXPECT(names(bad, "blk.0.ffn_gate_exps.weight is 2560x640x256, expected 2560x640x512"), "gate shape");
    EXPECT(names(bad, "blk.47.ffn_down_exps.weight"), "down shape on the last layer");
    EXPECT(names(bad, "blk.0.ffn_gate_inp.weight"), "router shape");
  }
  {
    Tensors t = tensors;
    t.erase("blk.5.ffn_up_exps.weight");
    EXPECT(names(file.mismatches(good, t), "blk.5.ffn_up_exps.weight is missing"), "a missing expert tensor");
  }

  // Every size is compared, and a difference does not hide another.
  {
    Meta m = good;
    m["qwen4exp.embedding_length"] = (int64_t)1024;
    m["qwen4exp.attention.head_count"] = (int64_t)8;
    const auto bad = file.mismatches(m, tensors);
    EXPECT(names(bad, "embedding_length is 1024"), "embedding_length");
    EXPECT(names(bad, "attention.head_count is 8"), "head_count");
  }
  {
    Meta m = good;
    m["qwen4exp.rope.freq_base"] = 10000.0;
    EXPECT(names(file.mismatches(m, tensors), "rope.freq_base"), "rope base");
  }
  {
    Meta m = good;
    m["qwen4exp.rope.dimension_sections"] = std::vector<int64_t>{16, 16, 0, 0};
    EXPECT(names(file.mismatches(m, tensors), "rope.dimension_sections"), "rope sections");
  }

  // The sizes that come from the file: another layer count or vocabulary is not a difference.
  {
    Meta m = good;
    m["qwen4exp.block_count"] = (int64_t)24;
    m["qwen4exp.attention.compress_ratios"] = ratios_for(24);
    Tensors t = file.tensors(file.experts, 24, file.ff);
    t["output.weight"].shape[1] = 1000;
    const auto s = read_shape(m, t);
    file.check_banks(s);
    EXPECT(shape_mismatches(s, t).empty(), "24 layers: '%s'", shape_mismatches(s, t).at(0).c_str());
    EXPECT(s.layers == 24 && s.vocab == 1000, "the file's sizes");
    EXPECT(s.attn(3) && !s.attn(4) && s.attn(23) && s.attn_layers() == 6, "which layers are attention");
    EXPECT(s.ple_hist() == Q_PLE_HIST, "positions of PLE history");
    EXPECT(s.kv_head_bytes() == KV_HEAD_BYTES, "a KV head's bytes in a cell");
    EXPECT(s.idx_key_bytes() == IDX_KEY_BYTES, "an indexer key's bytes in a cell");
    EXPECT(s.idx_cells() == Q_IDX_CELLS && s.idx_blocks() == Q_IDX_BLOCKS, "the indexer's cells and blocks");
    EXPECT(s.att_splits() == (Q_IDX_CELLS + 63) / 64, "attn_split's parts");
    EXPECT(s.idx_cand() == 2 * (Q_IDX_BLOCKS + 1) + 2, "words per row of the indexer's candidates");
    auto no_conv = s;
    no_conv.gdn_conv = 0;
    EXPECT(no_conv.ple_hist() == 0, "a convolution size of 0 does not wrap");
  }

  // Rules the sizes have to keep.
  {
    Meta m = good;
    m["qwen4exp.ssm.time_step_rank"] = (int64_t)40;
    m["qwen4exp.ssm.inner_size"] = (int64_t)(40 * Q_GDN_D);
    EXPECT(names(file.mismatches(m, tensors), "ssm.time_step_rank 40 is not a multiple"), "value heads");
    m = good;
    m["qwen4exp.ssm.inner_size"] = (int64_t)1;
    EXPECT(names(file.mismatches(m, tensors), "ssm.inner_size"), "inner size");
    m = good;
    m["qwen4exp.expert_shared_feed_forward_length"] = (int64_t)320;
    EXPECT(names(file.mismatches(m, tensors), "expert_shared_feed_forward_length"), "shared expert width");
    m = good;
    m["qwen4exp.embedding_length_per_layer_input"] = (int64_t)100;
    EXPECT(names(file.mismatches(m, tensors), "n-gram heads"), "n-gram rows");
    for (const char *key : {"block_count", "ssm.group_count", "full_attention_interval", "expert_feed_forward_length"}) {
      m = good;
      m[std::string("qwen4exp.") + key] = (int64_t)0;
      EXPECT(names(file.mismatches(m, tensors), std::string(key) + " is 0"), "%s of 0", key);
    }
  }

  // Which layers have an indexer.
  {
    Meta m = good;
    std::get<std::vector<int64_t>>(m["qwen4exp.attention.compress_ratios"])[0] = Q_IDX_BLOCK;
    EXPECT(names(file.mismatches(m, tensors), "attention.compress_ratios[0] is 4"), "a ratio on a recurrent layer");
    m = good;
    std::get<std::vector<int64_t>>(m["qwen4exp.attention.compress_ratios"]).pop_back();
    EXPECT(names(file.mismatches(m, tensors), "has 47 values for 48 layers"), "a ratio short");
    m = good;
    m["qwen4exp.attention.compress_ratios"] = std::vector<int64_t>(file.layers, 0);
    EXPECT(names(file.mismatches(m, tensors), "compress_ratios is 0"), "no layer with a ratio");
  }

  // Sharing between cards.
  {
    const auto s = read_shape(good, tensors);
    EXPECT(check_split(s, tensors, 1).empty() && check_split(s, tensors, 2).empty(), "one and two cards");
    Tensors t = tensors;
    t["output.weight"].shape[1] = 1001;
    const auto odd = read_shape(good, t);
    EXPECT(check_split(odd, t, 1).empty(), "any vocabulary on one card");
    EXPECT(names(check_split(odd, t, 2), "output.weight's rows 1001 does not divide equally"), "odd vocabulary");
    Meta m = good;
    m["qwen4exp.ssm.group_count"] = (int64_t)15;
    EXPECT(names(check_split(read_shape(m, tensors), tensors, 2), "ssm.group_count 15"), "odd key heads");
    t = tensors;
    t["blk.2.ffn_down_exps.weight"].type = QT_Q2_0;
    EXPECT(check_split(read_shape(good, t), t, 2).empty(), "Q2_0 down: 320 columns are 5 blocks");
    m = good;
    m["qwen4exp.expert_feed_forward_length"] = (int64_t)200;
    EXPECT(names(check_split(read_shape(m, t), t, 2), "blk.2.ffn_down_exps.weight: a card's 100 columns"),
           "down columns off the blocks");
  }

  // What read_shape refuses.
  {
    Meta m = good;
    m.erase("qwen4exp.expert_count");
    EXPECT(file.read_error(m, tensors).find("GGUF key missing: qwen4exp.expert_count") != std::string::npos, "missing key");
    m = good;
    m["qwen4exp.expert_count"] = std::string("512");
    EXPECT(file.read_error(m, tensors).find("not an integer") != std::string::npos, "wrong kind");
    m = good;
    m["qwen4exp.expert_count"] = (int64_t)-1;
    EXPECT(file.read_error(m, tensors).find("out of range") != std::string::npos, "negative");
    Tensors t = tensors;
    t.erase("output.weight");
    EXPECT(file.read_error(good, t).find("output.weight") != std::string::npos, "no output.weight");
  }

  std::printf("shape_test: ok\n");
  return 0;
}
