// Synthetic GGUF tables for the Qwen shape tests. Include the model's kernel_sizes.h and layout.h first.
#pragma once

#include <stdexcept>
#include <utility>

#include "models/shared/qwen-family/banks.h"
#include "test_util.h"

namespace {

using engine::GgufTensor;
using engine::GgufValue;
using engine::qwen_family::Shape;
using engine::qwen_family::Tensors;
using engine::qwen_family::check_split;
using Meta = engine::qwen_family::Metadata;

constexpr uint32_t kKeyHeads = 16, kVocab = 248320;

// The compress ratios of a file of this many layers: the indexer's block on every fourth layer.
std::vector<int64_t> ratios_for(uint32_t layers) {
  std::vector<int64_t> ratios(layers, 0);
  for (uint32_t l = 3; l < layers; l += 4) ratios[l] = Q_IDX_BLOCK;
  return ratios;
}

void add(Tensors &t, const std::string &name, std::vector<uint64_t> shape) {
  GgufTensor g;
  g.name = name;
  g.shape = std::move(shape);
  t[name] = std::move(g);
}

bool names(const std::vector<std::string> &bad, const std::string &text) {
  for (const std::string &b : bad)
    if (b.find(text) != std::string::npos) return true;
  return false;
}

struct QwenFile {
  uint32_t layers, value_heads, ff, experts, context, ple_input;
  bool packed;
  Shape (*read)(const Meta &, const Tensors &);
  std::vector<std::string> (*check)(const Shape &, const Tensors &);

  Meta metadata() const {
    Meta m;
    const auto set = [&](const std::string &key, GgufValue v) { m["qwen4exp." + key] = std::move(v); };
    set("embedding_length", (int64_t)Q_EMBD);
    set("block_count", (int64_t)layers);
    set("hyper_connection.count", (int64_t)Q_HC);
    set("hyper_connection.low_rank", (int64_t)Q_HC_LR);
    set("ssm.group_count", (int64_t)kKeyHeads);
    set("ssm.time_step_rank", (int64_t)value_heads);
    set("ssm.state_size", (int64_t)Q_GDN_D);
    set("ssm.inner_size", (int64_t)(value_heads * Q_GDN_D));
    set("ssm.conv_kernel", (int64_t)Q_GDN_CONV);
    set("attention.head_count", (int64_t)Q_ATT_H);
    set("attention.head_count_kv", (int64_t)Q_ATT_KV);
    set("attention.key_length", (int64_t)Q_ATT_D);
    set("attention.value_length", (int64_t)Q_ATT_D);
    set("context_length", (int64_t)context);
    set("rope.dimension_count", (int64_t)Q_ROT);
    set("rope.freq_base", (double)Q_ROPE_BASE);
    set("rope.dimension_sections", std::vector<int64_t>{Q_ROPE_SEC_T, Q_ROPE_SEC_H, Q_ROPE_SEC_W, 0});
    set("attention.layer_norm_rms_epsilon", (double)Q_EPS);
    set("attention.indexer.head_count", (int64_t)Q_IDX_H);
    set("attention.indexer.key_length", (int64_t)Q_IDX_D);
    set("attention.indexer.top_k", (int64_t)Q_IDX_TOPK);
    set("attention.compress_ratios", ratios_for(layers));
    set("full_attention_interval", (int64_t)4);
    set("expert_count", (int64_t)experts);
    set("expert_used_count", (int64_t)Q_USED);
    set("expert_feed_forward_length", (int64_t)ff);
    set("expert_shared_feed_forward_length", (int64_t)ff);
    set("ple.head_vocab_sizes", std::vector<int64_t>(16, 1));
    set("embedding_length_per_layer_input", (int64_t)ple_input);
    set("ple.ngram_size", (int64_t)Q_PLE_DIL);
    if (packed) set("ple.conv_kernel", (int64_t)4);
    return m;
  }

  Tensors tensors(uint64_t count) const { return tensors(count, layers, ff); }

  Tensors tensors(uint64_t count, uint32_t depth, uint32_t width) const {
    Tensors t;
    add(t, "output.weight", {Q_EMBD, kVocab});
    for (uint32_t l = 0; l < depth; l++) {
      const std::string b = "blk." + std::to_string(l) + ".";
      add(t, b + "ffn_gate_exps.weight", {Q_EMBD, width, count});
      add(t, b + "ffn_up_exps.weight", {Q_EMBD, width, count});
      add(t, b + "ffn_down_exps.weight", {width, Q_EMBD, count});
      add(t, b + "ffn_gate_inp.weight", {Q_EMBD, count});
      if (packed && (l + 1) % 4 != 0) {
        add(t, b + "attn_qkv_gate.weight", {Q_EMBD, 2 * (kKeyHeads + value_heads) * Q_GDN_D});
        add(t, b + "ssm_beta_alpha.weight", {Q_EMBD, 2 * value_heads});
      }
    }
    return t;
  }

  std::vector<std::string> mismatches(const Meta &m, const Tensors &t) const { return check(read(m, t), t); }

  std::string read_error(const Meta &m, const Tensors &t) const {
    try {
      read(m, t);
    } catch (const std::runtime_error &e) {
      return e.what();
    }
    return "";
  }

  auto check_banks(const Shape &s) const {
    const auto banks = engine::qwen_family::bank_layout(s);
    const auto &last = banks.target().back();
    EXPECT(last.id == s.layers - 1 && last.layer == last.id && last.experts == experts && last.used == Q_USED,
           "target bank IDs and routing width");
    EXPECT(last.inputs == Q_EMBD && last.hidden == ff && last.outputs == Q_EMBD && banks.draft().empty(),
           "expert dimensions");
    EXPECT(banks.experts() == s.layers * experts && banks.blocks(1, s.layers) == std::make_pair(1u, s.layers),
           "target expert rows and cuts");
    return banks;
  }
};

}  // namespace
