#include "models/nemochonk/weights.h"

#include <stdexcept>
#include <string_view>
#include <utility>

#include "load/safetensors.h"
#include "quant.h"
#include "util/json.h"

namespace engine::nemochonk {
namespace {

constexpr std::string_view kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
using Shape = std::vector<uint64_t>;

bool same(const Json &a, const Json &b) {
  using Kind = Json::Kind;
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case Kind::Null: return true;
    case Kind::Bool: return a.boolean == b.boolean;
    case Kind::Number: return a.number == b.number;
    case Kind::String: return a.string == b.string;
    default: return false;  // required values hold no arrays; includes() compares objects
  }
}

// Whether params holds every value of required, at the same keys.
bool includes(const Json &params, const Json &required) {
  for (const auto &[key, value] : required.object) {
    const auto *actual = params.find(key);
    if (!actual || !(value.kind == Json::Kind::Object ? includes(*actual, value) : same(*actual, value))) return false;
  }
  return true;
}

constexpr std::string_view kParams = R"({
  "dim": 3072, "n_layers": 72, "hidden_dim": 12288, "vocab_size": 262144, "n_heads": 16, "n_kv_heads": 1,
  "head_dim": 256, "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "norm_eps": 1e-5,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "dsa": {"n_heads": 4, "head_dim": 128},
  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3,
          "conv_kernel_size": 4, "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": null}},
  "residual": {"wide_residual": {"num_residuals": 3}},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 4096, "expert_latent_dim": 768,
          "num_shared_experts": 1, "shortcut_moe_pos1": true, "expert_latent_rms_norm": true,
          "use_load_balancing_bias": true, "routed_scale": 3.16, "router_bias_space": "score",
          "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4"},
  "quantization": {"block_size_in": 32, "block_size_out": 1, "qformat_weight": "fp8_e4m3"},
  "converted": {"PackMxfp4RoutedExperts": true}
})";

constexpr std::string_view kDraftParams = R"({"mtp": {
  "n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
  "is_moe": true, "shortcut_moe": true, "nope": "nope", "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048}
}})";

}  // namespace

bool matches(const SafetensorsSource &source) {
  static const Json required = parse_json(kParams);
  return includes(source.params, required);
}

Weights load_weights(const std::string &path, bool draft) {
  return load_weights(SafetensorsSource(path), draft);
}

Weights load_weights(const SafetensorsSource &source, bool draft) {
  if (!matches(source)) throw std::runtime_error("params.json: expected NemoChonk Nano MXFP4");
  auto files = source.read();
  Weights result{std::move(files.paths)};
  auto span = [&](const std::string &name, const char *dtype, const Shape &shape) {
    const auto it = files.tensors.find(name);
    if (it == files.tensors.end() || it->second.dtype != dtype || it->second.shape != shape)
      throw std::runtime_error(name + ": missing or wrong dtype or shape");
    const auto part = it->second.span;
    files.tensors.erase(it);
    return part;
  };
  auto add = [&](const std::string &name, const Shape &shape, SplitAxis axis = SplitAxis::whole,
                 uint32_t type = QT_BF16) -> Weight & {
    Weight w{type, shape};
    w.split = axis;
    if (type == QT_MXFP4) {
      const auto rows = shape[0], cols = shape[1];
      w.data = span(name, "U8", {rows, cols / 2});
      w.scale = span(name + "_scale", "U8", {rows, cols / quant_block_values(type)});
      if (w.data.bytes + w.scale->bytes != rows * cols / quant_block_values(type) * quant_block_bytes(type))
        throw std::runtime_error(name + ": wrong MXFP4 byte length");
    } else {
      w.data = span(name, type == QT_F32 ? "F32" : "BF16", shape);
    }
    return result.tensors.emplace(name, std::move(w)).first->second;
  };
  auto projection = [&](const std::string &base, uint64_t rows, uint64_t cols, SplitAxis axis) {
    auto &w = add(base + ".weight", {rows, cols}, axis);
    w.qscale = span(base + ".qscale_weight", "F32", {rows, cols / 32});
  };
  auto attention = [&](const std::string &a) {
    for (const auto *suffix : {"bias", "weight"}) {
      add(a + "indexer.k_norm." + suffix, {128});
      add(a + "indexer.q_input_norm." + suffix, {3072});
    }
    add(a + "indexer.weights_proj.weight", {4, 3072});
    add(a + "indexer.wk.weight", {128, 3072});
    add(a + "indexer.wq_b.weight", {512, 3072});
    // The indexer uses the original BF16 values. Validate the unused draft scale too.
    if (a.starts_with("mtp_")) span(a + "indexer.wq_b.qscale_weight", "F32", {512, 96});
    projection(a + "wk", 256, 3072, SplitAxis::whole);
    projection(a + "wo", 3072, 4096, SplitAxis::columns);
    projection(a + "wq", 4096, 3072, SplitAxis::rows);
    projection(a + "wv", 256, 3072, SplitAxis::whole);
  };
  auto experts = [&](const std::string &layer) {
    add(layer + "gate.weight", {512, 3072});
    add(layer + "router_biases", {512}, SplitAxis::whole, QT_F32);
    add(layer + "routed_expert_down_proj.weight", {768, 3072});
    add(layer + "routed_expert_norm.weight", {768});
    add(layer + "routed_expert_up_proj.weight", {3072, 768});
    projection(layer + "shared_experts.w1", 4096, 3072, SplitAxis::rows);
    projection(layer + "shared_experts.w2", 3072, 4096, SplitAxis::columns);
    add(layer + "shortcut_moe_pre_norm.weight", {3072});
    for (int expert = 0; expert < 512; ++expert) {
      const auto base = layer + "experts." + std::to_string(expert);
      add(base + ".w1.weight", {4096, 768}, SplitAxis::rows, QT_MXFP4);
      add(base + ".w2.weight", {768, 4096}, SplitAxis::columns, QT_MXFP4);
    }
  };
  add("norm.weight", {3072});
  add("output.weight", {262144, 3072}, SplitAxis::rows);
  add("tok_embeddings.weight", {262144, 3072}, SplitAxis::columns);
  add("wide_residual_readout.read_logit", {3});
  for (size_t i = 0; i < kPattern.size(); ++i) {
    const char tag = kPattern[i];
    // Shortcut MoE shares the preceding attention layer's number.
    const auto layer = "layers." + std::to_string(i - (tag == 'E')) + ".";
    const auto block = layer + (tag == 'M' || tag == '*' ? "attention" : "ffn");
    add(block + "_norm.weight", {3072});
    add(block + "_connection.reader.read_logit", {3});
    add(block + "_connection.writer.discount.retention_logit", {3});
    add(block + "_connection.writer.write_logit", {3});
    const auto a = block + ".";
    if (tag == 'M') {
      add(a + "decay.A_log", {24}, SplitAxis::rows);
      add(a + "decay.dt_bias", {24}, SplitAxis::rows);
      add(a + "k_conv1d.weight", {9216, 4}, SplitAxis::rows);
      add(a + "q_conv1d.weight", {3072, 4}, SplitAxis::rows);
      add(a + "v_conv1d.weight", {4608, 4}, SplitAxis::rows);
      add(a + "o_norm.weight", {1536});
      add(a + "w_beta.weight", {72, 3072}, SplitAxis::rows);
      add(a + "w_decay.weight", {24, 3072}, SplitAxis::rows);
      add(a + "wk.weight", {9216, 3072}, SplitAxis::rows);
      add(a + "wo.weight", {3072, 1536}, SplitAxis::columns);
      add(a + "wo_gate.weight", {1536, 3072}, SplitAxis::rows);
      add(a + "wq.weight", {3072, 3072}, SplitAxis::rows);
      add(a + "wv.weight", {4608, 3072}, SplitAxis::rows);
    } else if (tag == '*') {
      attention(a);
    } else if (tag == '-') {
      projection(layer + "ffn.ffn.w1", 12288, 3072, SplitAxis::rows);
      projection(layer + "ffn.ffn.w2", 3072, 12288, SplitAxis::columns);
    } else {
      experts(layer);
      add(layer + "shortcut_moe_reader.read_logit", {3});
    }
  }
  if (draft) {
    if (!includes(source.params, parse_json(kDraftParams)))
      throw std::runtime_error("params.json: expected Nano sequential MTP");
    projection("mtp_linear", 3072, 6144, SplitAxis::columns);
    for (const auto *norm : {"mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm",
                             "mtp_layers.0.ffn_norm"})
      add(std::string(norm) + ".weight", {3072});
    attention("mtp_layers.0.attention.");
    experts("mtp_layers.0.");
  }
  for (const auto &[name, t] : files.tensors) {
    if (name.starts_with("mtp_")) {
      if (draft) throw std::runtime_error(name + ": unexpected Nano draft tensor");
      continue;
    }
    if (!name.starts_with("vision_") && !name.starts_with("patch_merger.") &&
        !name.starts_with("pre_mm_projector_norm.") && !name.ends_with(".attention.indexer.wq_b.qscale_weight"))
      throw std::runtime_error(name + ": unexpected Nano tensor");
  }
  return result;
}

}  // namespace engine::nemochonk
