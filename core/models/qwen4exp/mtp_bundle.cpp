// Read the trailing NextN block from the decoder's mapped shards. The kernels see the usual MTP layout.
#include "models/qwen4exp/mtp_bundle.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "ggml.h"
#include "load/runs.h"
#include "quant.h"

namespace engine::qwen4exp {

MtpBundle::MtpBundle(const MtpGeometry &s, const std::map<std::string, GgufTensor> &ts) {
  if (s.nextn != 1) throw std::runtime_error("bundled MTP needs one prediction block");
  const auto prefix = "blk." + std::to_string(s.layers) + ".";
  auto find = [&](const std::string &suffix) { return ts.find(prefix + suffix + ".weight"); };
  const auto E = s.embd, H = s.hc, D = s.embd * s.hc, L = s.hc_lr, F = s.ff;
  auto tensor = [&](const std::string &suffix, std::vector<uint64_t> dims, bool flat_norm = false) -> const GgufTensor * {
    auto it = find(suffix);
    if (it == ts.end()) throw std::runtime_error("bundled MTP lacks " + prefix + suffix + ".weight");
    const auto &t = it->second;
    if (t.shape != dims && !(flat_norm && t.shape == std::vector<uint64_t>{D}))
      throw std::runtime_error("bundled MTP: wrong shape for " + t.name);
    if (!quant_block_bytes(t.type) || !quant_block_values(t.type) || t.shape.front() % quant_block_values(t.type) ||
        (t.type != QT_F32 && !ggml_get_type_traits((ggml_type)t.type)->to_float))
      throw std::runtime_error("bundled MTP: unreadable rows in " + t.name);
    return &t;
  };
  auto add = [&](const std::string &raw, const std::string &suffix, uint32_t cols, uint32_t rows = 0) {
    auto *t = tensor(suffix, rows ? std::vector<uint64_t>{cols, rows} : std::vector<uint64_t>{cols});
    dense_[raw + ".weight"] = {t, 0, 0, rows ? rows : 1u, cols};
  };
  auto norm = [&](const std::string &raw, const std::string &suffix) {
    auto *t = tensor(suffix, {E, H}, true);
    dense_[raw + ".weight"] = {t, 0, 0, (uint32_t)t->rows(), (uint32_t)t->shape[0]};
  };
  add("mtp.pre_fc_norm_embedding", "nextn.enorm", E);
  norm("mtp.pre_fc_norm_hidden", "nextn.hnorm");
  const auto *eh = tensor("nextn.eh_proj", {2 * E, E});
  dense_["mtp.fc_embedding.weight"] = {eh, 0, 0, E, E};
  dense_["mtp.fc_hidden.weight"] = {eh, 0, E, E, E};
  const std::string layer = "mtp.layers.0.";
  for (bool ffn : {false, true}) {
    const auto raw = layer + (ffn ? "mlp" : "attn") + "_hyper_connection.";
    const std::string hc = ffn ? "hc_ffn_" : "hc_attn_";
    norm(raw + "hc_norm", hc + "norm");
    add(raw + "input_mix_weight_up", hc + "up", L, D);
    if (find(hc + "down_inject") != ts.end()) {
      auto *t = tensor(hc + "down_inject", {D, L + H});
      dense_[raw + "input_mix_weight_down.weight"] = {t, 0, 0, L, D};
      dense_[raw + "block_inject_weight.weight"] = {t, L, 0, H, D};
    } else {
      add(raw + "input_mix_weight_down", hc + "down", D, L);
      add(raw + "block_inject_weight", hc + "inject", D, H);
    }
  }
  const auto att = layer + "self_attn.";
  const auto Q = 2 * s.att_h * s.att_key, KV = s.att_kv * s.att_key;
  if (find("attn_qkv") != ts.end()) {
    auto *t = tensor("attn_qkv", {E, Q + 2 * KV});
    dense_[att + "q_proj.weight"] = {t, 0, 0, Q, E};
    dense_[att + "k_proj.weight"] = {t, Q, 0, KV, E};
    dense_[att + "v_proj.weight"] = {t, Q + KV, 0, KV, E};
  } else {
    add(att + "q_proj", "attn_q", E, Q);
    add(att + "k_proj", "attn_k", E, KV);
    add(att + "v_proj", "attn_v", E, KV);
  }
  add(att + "o_proj", "attn_output", Q / 2, E);
  add(att + "q_norm", "attn_q_norm", s.att_key);
  add(att + "k_norm", "attn_k_norm", s.att_key);
  const auto mlp = layer + "mlp.";
  auto router = find("ffn_gate_inp");
  if (router == ts.end() || router->second.shape.size() != 2 || router->second.shape[1] > UINT32_MAX ||
      router->second.shape[1] == 0)
    throw std::runtime_error("bundled MTP: missing router or invalid expert count");
  experts = (uint32_t)router->second.shape[1];
  add(mlp + "gate", "ffn_gate_inp", E, experts);
  add(mlp + "shared_expert_gate", "ffn_gate_inp_shexp", E);
  for (const auto *p : {"gate", "up", "down"}) {
    bool down = std::strcmp(p, "down") == 0;
    add(mlp + "shared_expert." + p + "_proj", std::string("ffn_") + p + "_shexp", down ? F : E, down ? E : F);
  }
  const std::string mixer = "mtp.hyper_connection_mixer.";
  norm(mixer + "hc_norm", "nextn.hc_head_norm");
  add(mixer + "input_mix_weight_down", "nextn.hc_head_down", D, L);
  add(mixer + "input_mix_weight_up", "nextn.hc_head_up", L, D);
  if (find("ffn_gate_up_exps") != ts.end()) {
    auto *t = tensor("ffn_gate_up_exps", {E, 2 * F, experts});
    routed_[0] = {t, 0, 0, F, E};
    routed_[1] = {t, F, 0, F, E};
  } else {
    routed_[0] = {tensor("ffn_gate_exps", {E, F, experts}), 0, 0, F, E};
    routed_[1] = {tensor("ffn_up_exps", {E, F, experts}), 0, 0, F, E};
  }
  routed_[2] = {tensor("ffn_down_exps", {F, E, experts}), 0, 0, E, F};
}

void MtpBundle::View::read(uint64_t first_row, uint32_t nrows, uint32_t first_col, uint32_t ncols, float *out) const {
  const uint32_t qk = quant_block_values(t->type), bb = quant_block_bytes(t->type);
  const uint32_t start = col + first_col, skip = start % qk;
  const uint64_t stride = t->row_bytes();
  auto *src = t->data + (row + first_row) * stride + (start / qk) * bb;
  auto convert = ggml_get_type_traits((ggml_type)t->type)->to_float;
  auto decode = [&](const uint8_t *p, float *dst, size_t n) {
    if (t->type == QT_F32) std::memcpy(dst, p, n * sizeof(float));
    else convert(p, dst, n);
  };
  if (start == 0 && ncols == t->shape[0]) {
    decode(src, out, (size_t)nrows * ncols);
    return;
  }
  const uint32_t n = ((skip + ncols + qk - 1) / qk) * qk;
  std::vector<float> tmp(n == ncols ? 0 : n);
  for (uint32_t r = 0; r < nrows; ++r, src += stride, out += ncols) {
    if (tmp.empty()) decode(src, out, ncols);
    else {
      decode(src, tmp.data(), n);
      std::copy_n(tmp.data() + skip, ncols, out);
    }
  }
}

const MtpBundle::View &MtpBundle::view(const std::string &name, size_t elements) const {
  const auto &v = dense_.at(name);
  if ((uint64_t)v.rows * v.cols != elements) throw std::runtime_error("bundled MTP: wrong size for " + name);
  return v;
}

std::vector<float> MtpBundle::values(const std::string &name, size_t elements) const {
  const auto &v = view(name, elements);
  std::vector<float> out(elements);
  v.read(0, v.rows, 0, v.cols, out.data());
  return out;
}

std::vector<uint16_t> MtpBundle::bf16(const std::string &name, size_t elements) const {
  const auto &v = view(name, elements);
  std::vector<uint16_t> out(elements);
  if (v.t->type == QT_BF16) {
    for (uint32_t r = 0; r < v.rows; ++r)
      std::memcpy(out.data() + (size_t)r * v.cols,
                  v.t->data + (uint64_t)(v.row + r) * v.t->row_bytes() + v.col * 2, v.cols * 2);
  } else {
    std::vector<float> row(v.cols);
    for (uint32_t r = 0; r < v.rows; ++r) {
      v.read(r, 1, 0, v.cols, row.data());
      ggml_fp32_to_bf16_row(row.data(), reinterpret_cast<ggml_bf16_t *>(out.data() + (size_t)r * v.cols), v.cols);
    }
  }
  return out;
}

void MtpBundle::check_split(uint32_t cards) const {
  const uint32_t block = quant_block_values(QT_IQ4_NL);
  if (!cards || routed_[0].cols % block ||
      routed_[2].cols % cards || (routed_[2].cols / cards) % block)
    throw std::runtime_error("bundled MTP: each card needs whole IQ4_NL blocks of an expert");
}

void MtpBundle::pack_expert(uint32_t expert, uint32_t card, uint32_t cards, uint8_t *gate, uint8_t *up,
                            uint8_t *down) const {
  uint8_t *dst[] = {gate, up, down};
  std::vector<float> f;
  std::vector<uint8_t> q;
  for (size_t i = 0; i < 3; ++i) {
    const auto &v = routed_[i];
    const uint32_t nr = i == 2 ? v.rows : v.rows / cards, nc = i == 2 ? v.cols / cards : v.cols;
    const uint64_t r0 = expert * v.t->shape[1] + (i == 2 ? 0 : card * nr);
    const uint32_t c0 = i == 2 ? card * nc : 0;
    if (v.t->type == QT_IQ4_NL) {
      to_runs(QT_IQ4_NL, {{v.t->data, v.t->row_bytes(), v.row + r0, nr, c0 / 32, nc / 32}}, dst[i]);
    } else {
      f.resize((size_t)nr * nc);
      v.read(r0, nr, c0, nc, f.data());
      const auto stride = ggml_row_size(GGML_TYPE_IQ4_NL, nc);
      q.resize(nr * stride);
      ggml_quantize_chunk(GGML_TYPE_IQ4_NL, f.data(), q.data(), 0, nr, nc, nullptr);
      to_runs(QT_IQ4_NL, {{q.data(), stride, 0, nr, 0, nc / 32}}, dst[i]);
    }
  }
}

void MtpBundle::release_experts(const GgufModel &model, uint32_t first, uint32_t count) const {
  const GgufTensor *previous = nullptr;
  for (const auto &v : routed_) {
    auto *t = v.t;
    if (t != previous) model.release(*t, first * (t->bytes / experts), count * (t->bytes / experts));
    previous = t;
  }
}

}  // namespace engine::qwen4exp
