#include "models/nemochonk/weights.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "load/safetensors.h"
#include "models/nemochonk/kernel_sizes.h"
#include "models/nemochonk/gguf.h"
#include "quant.h"
#include "util/json.h"

namespace engine::nemochonk {
namespace {

constexpr std::string_view kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
using Shape = std::vector<uint64_t>;

bool same(const Json &a, const Json &b) {
  using Kind = Json::Kind;
  switch (a.kind) {
    case Kind::Null: return true;
    case Kind::Bool: return a.boolean == b.boolean;
    case Kind::Number: return a.number == b.number;
    case Kind::String: return a.string == b.string;
    default: return false;  // required values hold no arrays; mismatch() compares objects
  }
}

// Return the path of the first missing or unsupported parameter.
std::string mismatch(const Json &params, const Json &required) {
  for (const auto &[key, value] : required.object) {
    const auto *actual = params.find(key);
    if (!actual || actual->kind != value.kind) return key;
    if (value.kind == Json::Kind::Object) {
      const auto child = mismatch(*actual, value);
      if (!child.empty()) return key + "." + child;
    } else if (!same(*actual, value)) {
      return key;
    }
  }
  return {};
}

constexpr std::string_view kKernelParams = R"({
  "dim": 3072, "n_layers": 72, "n_heads": 16, "n_kv_heads": 1,
  "head_dim": 256, "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "norm_eps": 1e-5,
  "layer_naming_convention": "megatron", "tied_embeddings": false, "unemb_logits_in_fp32": true,
  "softmax_tanh_gating": null, "llama_4_scaling": null, "ssmax_scaling": false, "lerope": false,
  "kv_sharing": null, "q_lora_rank": null, "kv_lora_rank": null, "qk_rope_head_dim": null,
  "qk_nope_head_dim": null, "v_head_dim": null,
  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3,
          "conv_kernel_size": 4, "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": null}},
  "residual": {"residual_discount": null, "wide_residual": {
    "num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 4096, "expert_latent_dim": 768,
          "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "route_every_n": 1, "first_k_dense_replace": 0,
          "num_shared_experts": 1, "shortcut_moe_pos1": true, "expert_latent_rms_norm": true,
          "use_load_balancing_bias": true, "routed_scale": 3.16, "router_bias_space": "score",
          "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4"},
  "quantization": {"block_size_in": 32, "block_size_out": 1, "qformat_weight": "fp8_e4m3",
                   "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true,
                   "quantize_attn_projections": true, "quantize_indexer_q_projection": true},
  "converted": {"PackMxfp4RoutedExperts": true}
})";

constexpr std::string_view kDraftParams = R"({"mtp": {
  "n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
  "is_moe": true, "shortcut_moe": true, "dspark": null
}})";

Json required_params(bool draft) {
  auto params = parse_json(draft ? kDraftParams : kKernelParams);
  auto &model = draft ? params.object.at("mtp") : params;
  model.object["nope"] = Json{.kind = Json::Kind::String, .string = "nope"};
  model.object["ragged_attention"] = Json{};
  auto &dsa = model.object["dsa"];
  dsa = parse_json(R"({"n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
                        "ssmax_scaling": false, "sharing": null})");
  dsa.object["topk"] = Json{.kind = Json::Kind::Number, .number = NANO_IDX_TOPK};
  dsa.object["norm_eps"] = Json{.kind = Json::Kind::Number, .number = NANO_IDX_EPS};
  if (!draft) dsa.object.erase("sharing");
  return params;
}

std::string sharing(std::string_view pattern) {
  std::string result;
  for (char tag : pattern) {
    if (!result.empty()) result += ',';
    result += tag == '*' ? "full" : "off";
  }
  return result;
}

std::string read_shape(const Json &params, bool draft, ModelShape &shape) {
  static const Json target = required_params(false), mtp = required_params(true);
  auto key = mismatch(params, target);
  if (key.empty() && draft) key = mismatch(params, mtp);
  if (!key.empty()) return key;
  auto aligned = [&](const char *name, uint32_t &size, uint32_t multiple, uint32_t minimum) {
    const auto *v = params.find(name);
    if (!v || v->kind != Json::Kind::Number || v->number < minimum || v->number > size ||
        std::floor(v->number) != v->number || uint32_t(v->number) % multiple)
      return false;
    size = uint32_t(v->number);
    return true;
  };
  // Both halves must fill complete activation and draft head work groups.
  if (!aligned("hidden_dim", shape.hidden_dim, 256, 256)) return "hidden_dim";
  if (!aligned("vocab_size", shape.vocab_size, 64, 1256)) return "vocab_size";
  const auto *p = params.find("hybrid_layer_pattern");
  if (!p || p->kind != Json::Kind::String || p->string.size() != kPattern.size()) return "hybrid_layer_pattern";
  const auto &pattern = p->string;
  // The replay, recurrent state and expert tables reserve fixed counts, not fixed layer numbers.
  for (char tag : std::string_view("M*E-"))
    if (std::count(pattern.begin(), pattern.end(), tag) != std::count(kPattern.begin(), kPattern.end(), tag))
      return "hybrid_layer_pattern";
  for (size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] == 'E' && (!i || (pattern[i - 1] != 'M' && pattern[i - 1] != '*')))
      return "hybrid_layer_pattern";
  }
  if (pattern.front() == '-' || pattern.find("--") != std::string::npos) return "hybrid_layer_pattern";
  shape.pattern = pattern;
  const auto *mode = params.at("dsa").find("sharing");
  if (!mode || mode->kind != Json::Kind::String || mode->string != sharing(pattern)) return "dsa.sharing";
  const auto *length = params.find("max_position_embeddings");
  if (!length || length->kind != Json::Kind::Number || length->number < 1 || length->number > UINT32_MAX ||
      std::floor(length->number) != length->number)
    return "max_position_embeddings";
  shape.max_position_embeddings = uint32_t(length->number);
  auto flags = [](const Json &dsa, bool &index, bool &kv) -> std::string {
    for (auto [name, out] : {std::pair{"fp8_indexer", &index}, std::pair{"fp8_kv_cache", &kv}}) {
      if (const auto *value = dsa.find(name)) {
        if (value->kind != Json::Kind::Bool) return std::string("dsa.") + name;
        *out = value->boolean;
      }
    }
    return {};
  };
  key = flags(params.at("dsa"), shape.fp8_indexer, shape.fp8_kv_cache);
  if (!key.empty() || !draft) return key;
  key = flags(params.at("mtp").at("dsa"), shape.mtp_fp8_indexer, shape.mtp_fp8_kv_cache);
  return key.empty() ? key : "mtp." + key;
}

}  // namespace

Json target_params() {
  auto params = required_params(false);
  const ModelShape defaults;
  params.object["hidden_dim"] = Json{.kind = Json::Kind::Number, .number = double(defaults.hidden_dim)};
  params.object["vocab_size"] = Json{.kind = Json::Kind::Number, .number = double(defaults.vocab_size)};
  params.object["hybrid_layer_pattern"] = Json{.kind = Json::Kind::String, .string = std::string(kPattern)};
  params.object.at("dsa").object["sharing"] = Json{.kind = Json::Kind::String, .string = sharing(kPattern)};
  return params;
}

bool matches(const SafetensorsSource &source) {
  ModelShape shape;
  return read_shape(source.params, false, shape).empty();
}

Weights load_weights(const std::string &path, bool draft) {
  return load_weights(SafetensorsSource(path), draft);
}

// Both containers bind the same logical tensors. Only the source knows their physical order and scales.
static void bind_weights(Weights &result, bool draft, auto bind) {
  auto add = [&](const std::string &name, const Shape &shape, SplitAxis axis = SplitAxis::whole,
                 uint32_t type = QT_BF16, bool scaled = false) -> Weight & {
    Weight w{type, shape};
    w.split = axis;
    bind(name, w, scaled);
    return result.tensors.emplace(name, std::move(w)).first->second;
  };
  auto projection = [&](const std::string &base, uint64_t rows, uint64_t cols, SplitAxis axis) -> Weight & {
    return add(base + ".weight", {rows, cols}, axis, QT_BF16, true);
  };
  auto attention = [&](const std::string &a) {
    for (const auto *suffix : {"bias", "weight"}) {
      add(a + "indexer.k_norm." + suffix, {128});
      add(a + "indexer.q_input_norm." + suffix, {3072});
    }
    add(a + "indexer.weights_proj.weight", {4, 3072});
    add(a + "indexer.wk.weight", {128, 3072});
    // The indexer uses the original BF16 values. Discard the scale after validating it.
    projection(a + "indexer.wq_b", 512, 3072, SplitAxis::whole).qscale.reset();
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
  const auto &model = result.shape;
  add("norm.weight", {3072});
  add("output.weight", {model.vocab_size, 3072}, SplitAxis::rows);
  add("tok_embeddings.weight", {model.vocab_size, 3072}, SplitAxis::columns);
  add("wide_residual_readout.read_logit", {3});
  for (size_t i = 0; i < model.pattern.size(); ++i) {
    const char tag = model.pattern[i];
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
      projection(layer + "ffn.ffn.w1", model.hidden_dim, 3072, SplitAxis::rows);
      projection(layer + "ffn.ffn.w2", 3072, model.hidden_dim, SplitAxis::columns);
    } else {
      experts(layer);
      add(layer + "shortcut_moe_reader.read_logit", {3});
    }
  }
  if (draft) {
    projection("mtp_linear", 3072, 6144, SplitAxis::columns);
    for (const auto *norm : {"mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm",
                             "mtp_layers.0.ffn_norm"})
      add(std::string(norm) + ".weight", {3072});
    attention("mtp_layers.0.attention.");
    experts("mtp_layers.0.");
  }
}

Weights load_gguf(const std::string &path, const std::string &draft) {
  GgufModel model(path, GgufModel::Mxfp4::allow);
  const GgufBank target(model, 0, kPattern);
  Weights result{model.files()};
  result.gguf = true;
  result.shape.pattern = kPattern;
  const auto length = model.get_int("nemochonk.context_length");
  result.shape.max_position_embeddings = uint32_t(std::min<int64_t>(max_context, length));
  std::optional<GgufModel> head;
  std::optional<GgufBank> mtp;
  if (!draft.empty() && std::none_of(result.paths.begin(), result.paths.end(), [&](const auto &shard) {
        return std::filesystem::equivalent(draft, shard);
      })) {
    head.emplace(draft, GgufModel::Mxfp4::allow);
    mtp.emplace(*head, uint32_t(result.paths.size()), kPattern);
    result.shape.max_position_embeddings = uint32_t(
        std::min<int64_t>(result.shape.max_position_embeddings, head->get_int("nemochonk.context_length")));
    result.paths.insert(result.paths.end(), head->files().begin(), head->files().end());
  }
  bind_weights(result, !draft.empty(), [&](const std::string &name, Weight &w, bool) {
    (mtp && name.starts_with("mtp_") ? *mtp : target).bind(name, w);
  });
  return result;
}

Weights load_weights(const SafetensorsSource &source, bool draft) {
  ModelShape model;
  const auto key = read_shape(source.params, draft, model);
  if (!key.empty()) throw std::runtime_error("params.json: unsupported Nano parameter: " + key);
  auto files = source.read();
  Weights result{std::move(files.paths)};
  result.shape = model;
  auto span = [&](const std::string &name, const char *dtype, const Shape &shape) {
    const auto it = files.tensors.find(name);
    if (it == files.tensors.end() || it->second.dtype != dtype || it->second.shape != shape)
      throw std::runtime_error(name + ": missing or wrong dtype or shape");
    const auto part = it->second.span;
    files.tensors.erase(it);
    return part;
  };
  bind_weights(result, draft, [&](const std::string &name, Weight &w, bool scaled) {
    const auto &shape = w.shape;
    if (w.type == QT_MXFP4) {
      const auto rows = shape[0], cols = shape[1];
      w.data = span(name, "U8", {rows, cols / 2});
      w.scale = span(name + "_scale", "U8", {rows, cols / quant_block_values(w.type)});
      if (w.data.bytes + w.scale->bytes != rows * cols / quant_block_values(w.type) * quant_block_bytes(w.type))
        throw std::runtime_error(name + ": wrong MXFP4 byte length");
    } else {
      w.data = span(name, w.type == QT_F32 ? "F32" : "BF16", shape);
      if (scaled) w.qscale = span(name.substr(0, name.rfind('.')) + ".qscale_weight", "F32", {shape[0], shape[1] / 32});
    }
  });
  for (const auto &[name, t] : files.tensors) {
    if (name.starts_with("mtp_")) {
      if (draft) throw std::runtime_error(name + ": unexpected Nano draft tensor");
      continue;
    }
    if (!name.starts_with("vision_") && !name.starts_with("patch_merger.") &&
        !name.starts_with("pre_mm_projector_norm."))
      throw std::runtime_error(name + ": unexpected Nano tensor");
  }
  return result;
}

}  // namespace engine::nemochonk
