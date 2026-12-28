#include "models/nemochonk/gguf.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "ggml.h"
#include "models/shared/quant_ops.h"
#include "quant.h"

namespace engine::nemochonk {
namespace {

struct Field {
  std::string suffix;
  Transform transform = Transform::direct;
};

const std::unordered_map<std::string, Field> fields = {
    {"tok_embeddings.weight", {"token_embd.weight"}},
    {"output.weight", {"output.weight"}},
    {"norm.weight", {"output_norm.weight"}},
    {"wide_residual_readout.read_logit", {"hc_head_read.weight", Transform::read}},
    {"attention_norm.weight", {"attn_norm.weight"}},
    {"ffn_norm.weight", {"ffn_norm.weight"}},
    {"attention_connection.reader.read_logit", {"hc_attn_read.weight", Transform::read}},
    {"attention_connection.writer.write_logit", {"hc_attn_write.weight", Transform::write}},
    {"attention_connection.writer.discount.retention_logit", {"hc_attn_mix.weight", Transform::retention}},
    {"ffn_connection.reader.read_logit", {"hc_ffn_read.weight", Transform::read}},
    {"ffn_connection.writer.write_logit", {"hc_ffn_write.weight", Transform::write}},
    {"ffn_connection.writer.discount.retention_logit", {"hc_ffn_mix.weight", Transform::retention}},
    {"attention.wq.weight", {"attn_q.weight"}},
    {"attention.wk.weight", {"attn_k.weight"}},
    {"attention.wv.weight", {"attn_v.weight"}},
    {"attention.wo.weight", {"attn_output.weight"}},
    {"attention.wo_gate.weight", {"attn_gate.weight"}},
    {"attention.w_beta.weight", {"ssm_beta.weight", Transform::updates}},
    {"attention.w_decay.weight", {"ssm_alpha.weight"}},
    {"attention.o_norm.weight", {"ssm_norm.weight"}},
    {"attention.decay.A_log", {"ssm_a.weight", Transform::decay}},
    {"attention.decay.dt_bias", {"ssm_dt.bias"}},
    {"attention.q_conv1d.weight", {"ssm_conv1d.weight"}},
    {"attention.k_conv1d.weight", {"ssm_conv1d.weight", Transform::updates}},
    {"attention.v_conv1d.weight", {"ssm_conv1d.weight", Transform::updates}},
    {"attention.indexer.k_norm.weight", {"indexer.k_norm.weight"}},
    {"attention.indexer.k_norm.bias", {"indexer.k_norm.bias"}},
    {"attention.indexer.q_input_norm.weight", {"indexer.q_norm.weight"}},
    {"attention.indexer.q_input_norm.bias", {"indexer.q_norm.bias"}},
    {"attention.indexer.weights_proj.weight", {"indexer.proj.weight"}},
    {"attention.indexer.wk.weight", {"indexer.attn_k.weight"}},
    {"attention.indexer.wq_b.weight", {"indexer.attn_q_b.weight"}},
    {"ffn.ffn.w1.weight", {"ffn_up.weight"}},
    {"ffn.ffn.w2.weight", {"ffn_down.weight"}},
    {"gate.weight", {"ffn_gate_inp.weight"}},
    {"router_biases", {"exp_probs_b.bias"}},
    {"routed_expert_down_proj.weight", {"ffn_latent_down.weight"}},
    {"routed_expert_up_proj.weight", {"ffn_latent_up.weight"}},
    {"routed_expert_norm.weight", {"ffn_routed_norm.weight"}},
    {"shared_experts.w1.weight", {"ffn_up_shexp.weight"}},
    {"shared_experts.w2.weight", {"ffn_down_shexp.weight"}},
    {"shortcut_moe_pre_norm.weight", {"ffn_pre_exp_norm.weight"}},
    {"shortcut_moe_reader.read_logit", {"hc_moe_read.weight", Transform::read}},
    {"mtp_linear.weight", {"nextn.eh_proj.weight"}},
    {"mtp_norm_e.weight", {"nextn.enorm.weight"}},
    {"mtp_norm_h.weight", {"nextn.hnorm.weight"}},
    {"mtp_norm.weight", {"nextn.shared_head_norm.weight"}},
};

float logit(float p) {
  if (!(p >= 0 && p <= 1)) throw std::runtime_error("invalid Nano GGUF connection weight");
  if (p == 0 || p == 1) return p == 0 ? -100.f : 100.f;
  return std::log(p / (1 - p));
}

}  // namespace

GgufBank::GgufBank(const GgufModel &model, uint32_t first, std::string_view schedule)
    : file(model), first_shard(first), nextn(file.has("nemochonk.nextn_predict_layers")), pattern(schedule) {
  const auto check = [](bool ok, std::string key) {
    if (!ok) throw std::runtime_error("unsupported Nano GGUF: " + key);
  };
  check(file.get_string("general.architecture") == "nemochonk", "general.architecture");
  const std::string ns = "nemochonk.";
  const auto number = [&](const std::string &key, int value) {
    check(file.get_int(ns + key) == value, key);
  };
  number("embedding_length", 3072);
  number("vocab_size", 262144);
  number("attention.head_count", 16);
  number("attention.key_length", 256);
  number("attention.value_length", 256);
  number("expert_count", 512);
  number("expert_used_count", 10);
  number("expert_shared_count", 1);
  number("expert_gating_func", 2);
  number("moe_latent_size", 768);
  number("attention.indexer.head_count", 4);
  number("attention.indexer.key_length", 128);
  number("attention.indexer.top_k", 2048);
  number("ssm.conv_kernel", 4);
  number("ssm.group_count", 24);
  number("ssm.state_size", 128);
  number("ssm.time_step_rank", 24);
  number("ssm.inner_size", 1536);
  number("hyper_connection.count", 3);
  number("expert_weights_norm", 1);
  check(file.get_int(ns + "context_length") >= 131072, "context_length");
  check(file.get_string(ns + "router_bias_space") == "score", "router_bias_space");
  check(!file.has(ns + "ssm.decay_min"), "ssm.decay_min");
  check(float(file.get_float(ns + "expert_weights_scale")) == 3.16f, "expert_weights_scale");
  check(float(file.get_float(ns + "attention.layer_norm_rms_epsilon")) == 1e-5f, "layer_norm_rms_epsilon");
  check(float(file.get_float(ns + "attention.layer_norm_epsilon")) == 1e-6f, "layer_norm_epsilon");
  std::vector<int64_t> kv, ff, moe;
  for (char tag : pattern) {
    if (tag == 'M' || tag == '*') {
      kv.push_back(tag == '*');
      ff.push_back(0);
      moe.push_back(0);
    } else if (tag == '-') {
      ff.back() = 12288;
    } else {
      moe.back() = 4096;
    }
    blocks.push_back(unsigned(kv.size() - 1));
  }
  if (nextn) {
    number("nextn_predict_layers", 1);
    kv.push_back(1);
    ff.push_back(0);
    moe.push_back(4096);
  }
  number("block_count", int(kv.size()));
  check(file.get_ints(ns + "attention.head_count_kv") == kv, "attention.head_count_kv");
  check(file.get_ints(ns + "feed_forward_length") == ff, "feed_forward_length");
  check(file.get_ints(ns + "expert_feed_forward_length") == moe, "expert_feed_forward_length");
}

void GgufBank::bind(const std::string &name, Weight &w) const {
  std::string prefix, part = name;
  bool gdp = false;
  if (name.starts_with("layers.")) {
    const auto dot = name.find('.', 7);
    const auto layer = std::stoul(name.substr(7, dot - 7));
    prefix = "blk." + std::to_string(blocks.at(layer)) + ".";
    part = name.substr(dot + 1);
    gdp = pattern[layer] == 'M';
  } else if (name.starts_with("mtp_")) {
    if (!nextn) throw std::runtime_error("Nano GGUF has no MTP layer");
    prefix = "blk." + std::to_string(blocks.back() + 1) + ".";
    if (name.starts_with("mtp_layers.0.")) part = name.substr(13);
  }

  std::vector<uint64_t> shape(w.shape.rbegin(), w.shape.rend());
  uint64_t start = 0, count = 1;
  for (auto dim : shape) count *= dim;
  if (w.type == QT_MXFP4) {
    const auto id = std::stoul(part.substr(8));
    prefix += part.ends_with(".w1.weight") ? "ffn_up_exps.weight" : "ffn_down_exps.weight";
    start = id * count;
    shape.push_back(512);
  } else {
    const auto &field = fields.at(part);
    prefix += field.suffix;
    w.transform = field.transform;
    if (gdp && (part == "attention.wk.weight" || part == "attention.wv.weight"))
      w.transform = Transform::updates;
    if (w.transform == Transform::retention) {
      shape = {3, 3};
      count = 9;
    } else if (field.suffix == "ssm_conv1d.weight") {
      shape = {4, 16896};
      start = part == "attention.q_conv1d.weight" ? 0 : part == "attention.k_conv1d.weight" ? 3072 * 4 : 12288 * 4;
    }
  }
  const auto &t = file.tensor(prefix);
  while (shape.size() < t.shape.size()) shape.push_back(1);
  if (t.shape != shape) throw std::runtime_error(prefix + ": wrong Nano GGUF shape");
  if (w.type == QT_MXFP4 ? t.type != kGgufMxfp4 :
      w.type == QT_F32 ? t.type != QT_F32 :
      t.type != QT_BF16 && t.type != QT_F32 && t.type != QT_F16 && (t.type != QT_Q8_0 || shape[0] % 32))
    throw std::runtime_error(prefix + ": unsupported Nano GGUF type " + ggml_type_label(t.type));
  w.storage = t.type;
  w.data = {first_shard + t.shard, t.offset + ggml_type_bytes(t.type, start), ggml_type_bytes(t.type, count)};
}

uint64_t Weight::plane_bytes(bool scales) const {
  if (type == QT_MXFP4) return shape.at(0) * shape.at(1) / (scales ? 32 : 2);
  uint64_t bytes = type == QT_BF16 ? 2 : 4;
  for (auto dim : shape) bytes *= dim;
  return bytes;
}

void unpack_expert(std::span<uint8_t> matrix) {
  if (matrix.size() % 17) throw std::invalid_argument("incomplete ggml MXFP4 block");
  // Compact forwards: one block is copied before writing through its input. Only scales need scratch.
  std::vector<uint8_t> scales(matrix.size() / 17);
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = matrix[i * 17];
    std::array<uint8_t, 16> q;
    std::memcpy(q.data(), matrix.data() + i * 17 + 1, 16);
    for (int j = 0; j < 8; ++j) {
      matrix[i * 16 + j] = (q[2 * j] & 15) | (q[2 * j + 1] << 4);
      matrix[i * 16 + j + 8] = (q[2 * j] >> 4) | (q[2 * j + 1] & 240);
    }
  }
  std::memcpy(matrix.data() + scales.size() * 16, scales.data(), scales.size());
}

DiskSpan gguf_slice(const Weight &w, uint64_t pos, uint64_t bytes) {
  if (w.transform == Transform::retention) return w.data;
  if (w.transform == Transform::updates) {
    const auto group = w.plane_bytes() / (24 * 3);
    if (bytes != group || pos % group) throw std::invalid_argument("partial Nano GDP group");
    const auto id = pos / group;
    pos = ((id % 3) * 24 + id / 3) * group;
  }
  const auto width = w.type == QT_F32 ? 4 : 2;
  return {w.data.shard, w.data.offset + ggml_type_bytes(w.storage, pos / width),
          ggml_type_bytes(w.storage, bytes / width)};
}

void restore_trunk(const Weight &w, std::span<const uint8_t> source, std::span<uint8_t> out) {
  if (w.type == QT_F32 || (w.storage == QT_BF16 && w.transform <= Transform::updates)) {
    if (source.size() != out.size()) throw std::invalid_argument("wrong Nano GGUF trunk length");
    std::memcpy(out.data(), source.data(), out.size());
    return;
  }
  const bool diagonal = w.transform == Transform::retention;
  const auto n = out.size() / 2;
  if (out.size() % 2 || (diagonal && n != 3) || source.size() != ggml_type_bytes(w.storage, diagonal ? 9 : n))
    throw std::invalid_argument("wrong Nano GGUF trunk length");
  auto *dst = reinterpret_cast<uint16_t *>(out.data());
  if (w.storage == QT_Q8_0) {
    for (size_t i = 0; i < n; i += 32) {
      auto *block = source.data() + i / 32 * 34;
      uint16_t scale;
      std::memcpy(&scale, block, 2);
      const auto d = ggml_fp16_to_fp32(scale);
      for (int j = 0; j < 32; ++j) dst[i + j] = model_ops::bf16_bits(d * int8_t(block[2 + j]));
    }
    return;
  }
  for (size_t i = 0; i < (diagonal ? 9 : n); ++i) {
    float x;
    if (w.storage == QT_F32) {
      std::memcpy(&x, source.data() + i * 4, 4);
    } else {
      uint16_t bits;
      std::memcpy(&bits, source.data() + i * 2, 2);
      x = w.storage == QT_F16 ? ggml_fp16_to_fp32(bits) : std::bit_cast<float>(uint32_t(bits) << 16);
    }
    switch (w.transform) {
      case Transform::read: x = logit(x); break;
      case Transform::write: x = logit(x * 0.5f); break;
      case Transform::retention:
        if (i % 4) {
          if (x != 0) throw std::runtime_error("non-diagonal Nano GGUF residual mix");
          continue;
        }
        // BF16 can round 0.9 down to 0.8984375.
        if (!(x >= 0.8984375f && x <= 1)) throw std::runtime_error("invalid Nano GGUF retention");
        x = logit(std::max(0.f, 1.f - (1.f - x) * 10.f));
        break;
      case Transform::decay:
        if (!(x < 0)) throw std::runtime_error("invalid Nano GGUF decay");
        x = std::log(-x);
        break;
      default: break;
    }
    dst[diagonal ? i / 4 : i] = model_ops::bf16_bits(x);
  }
}

}  // namespace engine::nemochonk
