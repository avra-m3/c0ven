// A bundled NextN head read by the existing Qwen MTP layer: known projections, expert slices and invalid headers.
#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <vector>

#include "cpu/features.h"
#include "load/runs.h"
#include "models/qwen4exp/mtp_bundle.h"
#include "test_util.h"

namespace {

using engine::GgufTensor;
using engine::qwen4exp::MtpBundle;
using engine::qwen4exp::MtpGeometry;
constexpr uint32_t E = 128, F = 64, N = 4, H = 2, L = 32;
const std::string prefix = "blk.3.";

float value(uint32_t tag, size_t i) { return (int((tag * 67 + i * 31 + i / 71) % 193) - 96) / 8.0f; }

struct Head {
  MtpGeometry shape{};
  std::map<std::string, std::vector<uint8_t>> storage;
  std::map<std::string, GgufTensor> table;

  void add(const std::string &name, std::vector<uint64_t> dims, uint32_t tag = 0, ggml_type type = GGML_TYPE_F32) {
    auto key = prefix + name + ".weight";
    GgufTensor &t = table[key];
    t.name = key;
    t.type = type;
    t.shape = std::move(dims);
    t.bytes = t.rows() * ggml_row_size(type, t.shape[0]);
    auto &bytes = storage[key];
    bytes.resize(t.bytes);
    t.data = bytes.data();
    if (!tag) return;
    std::vector<float> v(t.elements());
    for (size_t i = 0; i < v.size(); ++i) v[i] = value(tag, i);
    if (type == GGML_TYPE_F32) {
      std::memcpy(bytes.data(), v.data(), bytes.size());
    } else {
      ggml_quantize_chunk(type, v.data(), bytes.data(), 0, t.rows(), t.shape[0], nullptr);
    }
  }

  explicit Head(bool merged) {
    shape.layers = 3;
    shape.nextn = 1;
    shape.embd = E;
    shape.ff = F;
    shape.hc = H;
    shape.hc_lr = L;
    shape.att_h = 4;
    shape.att_kv = 2;
    shape.att_key = 8;
    add("nextn.enorm", {E}, 1);
    add("nextn.hnorm", merged ? std::vector<uint64_t>{E, H} : std::vector<uint64_t>{E * H});
    add("nextn.eh_proj", {2 * E, E}, 2, merged ? GGML_TYPE_Q5_K : GGML_TYPE_BF16);
    add("nextn.hc_head_norm", {E * H});
    add("nextn.hc_head_down", {E * H, L});
    add("nextn.hc_head_up", {L, E * H});
    for (const std::string s : {"hc_attn_", "hc_ffn_"}) {
      add(s + "norm", {E * H});
      add(s + "up", {L, E * H});
      if (merged) {
        add(s + "down_inject", {E * H, L + H}, 3);
      } else {
        add(s + "down", {E * H, L}, 3);
        add(s + "inject", {E * H, H}, 4);
      }
    }
    if (merged) {
      add("attn_qkv", {E, 96}, 5);
    } else {
      add("attn_q", {E, 64}, 5);
      add("attn_k", {E, 16}, 6);
      add("attn_v", {E, 16}, 7);
    }
    add("attn_output", {32, E});
    for (const std::string s : {"attn_k_norm", "attn_q_norm"}) add(s, {8});
    add("ffn_gate_inp", {E, N});
    add("ffn_gate_inp_shexp", {E});
    for (const std::string s : {"ffn_gate_shexp", "ffn_up_shexp"}) add(s, {E, F});
    add("ffn_down_shexp", {F, E});
    if (merged) {
      add("ffn_gate_up_exps", {E, 2 * F, N}, 8, GGML_TYPE_IQ4_NL);
    } else {
      add("ffn_gate_exps", {E, F, N}, 8, GGML_TYPE_Q8_0);
      add("ffn_up_exps", {E, F, N}, 9, GGML_TYPE_Q8_0);
    }
    add("ffn_down_exps", {F, E, N}, 10, merged ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q8_0);
  }
};

// Independently gather this expert's rows and columns. Existing IQ4_NL bytes should survive the packing unchanged.
std::vector<uint8_t> expert_bytes(const GgufTensor &t, uint32_t row0, uint32_t rows, uint32_t col0, uint32_t cols) {
  auto type = static_cast<ggml_type>(t.type);
  size_t stride = t.row_bytes(), out_stride = ggml_row_size(GGML_TYPE_IQ4_NL, cols);
  std::vector<uint8_t> result(rows * out_stride);
  std::vector<float> row(t.shape[0]);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint8_t *src = t.data + (row0 + r) * stride;
    uint8_t *dst = result.data() + r * out_stride;
    if (type == GGML_TYPE_IQ4_NL) {
      std::memcpy(dst, src + ggml_row_size(type, col0), out_stride);
    } else {
      ggml_get_type_traits(type)->to_float(src, row.data(), t.shape[0]);
      ggml_quantize_chunk(GGML_TYPE_IQ4_NL, row.data() + col0, dst, 0, 1, cols, nullptr);
    }
  }
  return result;
}

void check(bool merged) {
  Head h(merged);
  MtpBundle bundle(h.shape, h.table);
  bool invalid_split = false;
  try {
    bundle.check_split(4);  // 16 down-projection columns is less than one IQ4_NL block
  } catch (const std::runtime_error &) {
    invalid_split = true;
  }
  EXPECT(invalid_split, "a partial card-local block was accepted");
  auto norm = bundle.values("mtp.pre_fc_norm_embedding.weight", E);
  for (uint32_t i = 0; i < E; ++i) EXPECT(norm[i] == value(1, i), "GGUF norm at %u changed", i);

  const auto &eh = h.table.at(prefix + "nextn.eh_proj.weight");
  std::vector<float> ref(E * 2 * E);
  ggml_get_type_traits(static_cast<ggml_type>(eh.type))->to_float(eh.data, ref.data(), ref.size());
  for (unsigned which : {0u, 1u}) {
    auto fc = bundle.bf16(which ? "mtp.fc_hidden.weight" : "mtp.fc_embedding.weight", E * E);
    for (uint32_t r = 0; r < E; ++r)
      for (uint32_t i = 0; i < E; ++i)
        EXPECT(fc[r * E + i] == ggml_fp32_to_bf16(ref[(2 * r + which) * E + i]).bits, "EH column split");
  }
  auto inject = bundle.values("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", H * E * H);
  for (size_t i = 0; i < inject.size(); ++i)
    EXPECT(inject[i] == (merged ? value(3, L * E * H + i) : value(4, i)), "HC inject row %zu", i / (E * H));
  auto v = bundle.values("mtp.layers.0.self_attn.v_proj.weight", E * 16);
  for (size_t i = 0; i < v.size(); ++i)
    EXPECT(v[i] == (merged ? value(5, 80 * E + i) : value(7, i)), "attention V row %zu", i / E);

  constexpr uint32_t e = N - 1;
  for (uint32_t cards : {1u, 2u}) {
    bundle.check_split(cards);
    const uint32_t ff = F / cards, blocks = E * ff / 32;
    std::array<std::vector<uint8_t>, 3> packed;
    for (auto &p : packed) p.resize(engine::runs_bytes(QT_IQ4_NL, blocks));
    for (uint32_t c = 0; c < cards; ++c) {
      bundle.pack_expert(e, c, cards, packed[0].data(), packed[1].data(), packed[2].data());
      for (unsigned which = 0; which < 3; ++which) {
        bool down = which == 2;
        const char *name = down ? "ffn_down_exps" : merged ? "ffn_gate_up_exps"
                                                           : which ? "ffn_up_exps" : "ffn_gate_exps";
        auto &t = h.table.at(prefix + name + ".weight");
        uint32_t row0 = down ? e * E : ((merged ? 2 * e + which : e) * F + c * ff);
        auto reference = expert_bytes(t, row0, down ? E : ff, down ? c * ff : 0, down ? ff : E);
        std::vector<uint8_t> actual(reference.size());
        engine::from_runs(QT_IQ4_NL, packed[which].data(), blocks, actual.data());
        EXPECT(actual == reference, "%s: wrong bytes on card %u of %u", name, c, cards);
      }
    }
  }

  auto refuses = [&] {
    try {
      MtpBundle unused(h.shape, h.table);
    } catch (const std::runtime_error &) {
      return true;
    }
    return false;
  };
  auto &dims = h.table.at(prefix + "nextn.eh_proj.weight").shape;
  std::swap(dims[0], dims[1]);
  EXPECT(refuses(), "accepted transposed EH weight");
  std::swap(dims[0], dims[1]);
  h.table.erase(prefix + "nextn.hnorm.weight");
  EXPECT(refuses(), "accepted head without hidden norm");
}

}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("this CPU lacks " + missing);
  check(false);
  check(true);
  return 0;
}
