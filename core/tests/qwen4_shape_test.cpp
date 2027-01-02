// Level 1 (docs/TESTING.md): the released Qwen4 decoder layout, its optional NextN block and packed weights.
#include <array>
#include <string>
#include <vector>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "models/shared/groups.h"
#include "models/shared/qwen-family/packed_weights.h"
#include "models/qwen4/shape.h"
#include "qwen_shape_fixture.h"

using engine::qwen4::read_shape;
using engine::qwen4::shape_mismatches;

constexpr QwenFile file{
    .layers = 40, .value_heads = 32, .ff = 512, .experts = 256,
    .context = 1048576, .ple_input = 128, .packed = true,
    .read = read_shape, .check = shape_mismatches,
};

int main() {
  // Qwen4-35B-A3B has the same expert count as Coder but a different embedding, router and attention layout.
  {
    Meta m = file.metadata();
    auto t = file.tensors(file.experts);
    t["blk.0.ffn_down_exps.weight"].type = QT_Q4_K;
    const auto s = read_shape(m, t);
    const auto banks = file.check_banks(s);
    engine::qwen_family::MtpShape head{};
    head.target.embd = Q_EMBD;
    head.experts = 512;
    head.used = Q_USED;
    head.ff = file.ff;
    const auto with_head = engine::qwen_family::bank_layout(s, head);
    EXPECT(with_head.experts() == banks.experts() && with_head.draft().size() == 1 &&
               with_head.draft()[0].id == file.layers && with_head.draft()[0].experts == 512,
           "a wider NextN bank has its own rows");
    EXPECT(shape_mismatches(s, t).empty(), "35B-A3B shape");
    EXPECT(s.idx_cells() == Q_IDX_CELLS && s.idx_cand() == Q_IDX_CAND, "QSA result and candidate row strides");
    EXPECT(Q_ATT_SLOTS == 8 && s.attn_layers() == 10, "35B-A3B attention layout");
    EXPECT(engine::qwen4::module("") == "qwen4_35b", "35B-A3B layer module");
    EXPECT(engine::qwen4::module("prompt") == "qwen4_35b_prompt", "35B-A3B prompt module");
    EXPECT(engine::qwen4::module("attn") == "qwen4_35b_attn", "35B-A3B attention module");
    EXPECT(check_split(s, t, 2).empty(), "the 256-column down shard is a whole Q4_K block");
    Meta with_nextn = m;
    with_nextn["qwen4exp.block_count"] = (int64_t)41;
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)1;
    auto &ratios = std::get<std::vector<int64_t>>(with_nextn["qwen4exp.attention.compress_ratios"]);
    ratios.push_back(4);
    const auto decoder = read_shape(with_nextn, t);
    EXPECT(decoder.layers == 40 && shape_mismatches(decoder, t).empty(), "NextN is not a decoder layer");
    add(t, "blk.40.nextn.eh_proj.weight", {2 * Q_EMBD, Q_EMBD});
    EXPECT(read_shape(with_nextn, t).layers == 40, "accept a materialized NextN block");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)2;
    const auto tail_error = file.read_error(with_nextn, t);
    EXPECT(tail_error.find("nextn_predict_layers") != std::string::npos &&
               tail_error.find("blk.39.") != std::string::npos,
           "NextN cannot hide a decoder block");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)1;
    ratios.pop_back();
    EXPECT(!file.read_error(with_nextn, t).empty(), "cannot truncate an incomplete per-block table");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)42;
    EXPECT(!file.read_error(with_nextn, t).empty(), "cannot remove more than block_count layers");
    m["qwen4exp.expert_count"] = (int64_t)512;
    EXPECT(file.mismatches(m, file.tensors(512)).empty(), "512 router rows");
    m["qwen4exp.expert_count"] = (int64_t)383;
    EXPECT(file.mismatches(m, file.tensors(383)).empty(), "partial sub-group");
    EXPECT(names(file.mismatches(m, t), "blk.0.ffn_gate_inp.weight"), "mismatched router metadata");
    m["qwen4exp.expert_count"] = (int64_t)7;
    m["qwen4exp.expert_used_count"] = (int64_t)10;
    m["qwen4exp.hyper_connection.low_rank"] = (int64_t)320;
    const auto bad = file.mismatches(m, t);
    EXPECT(names(bad, "expert_count") && names(bad, "expert_used_count") && names(bad, "hyper_connection.low_rank"),
           "do not mix independently supported sizes across shapes");
  }

  {
    const auto m = file.metadata();
    auto t = file.tensors(file.experts);
    t["output.weight"].shape = {Q_EMBD / 2, 2ull * kVocab};
    const auto error = file.read_error(m, t);
    EXPECT(error.find("output.weight") != std::string::npos &&
               error.find(std::to_string(Q_EMBD / 2)) != std::string::npos &&
               error.find(std::to_string(Q_EMBD)) != std::string::npos,
           "output.weight must match the embedding width");
    t["output.weight"].shape = {kVocab, Q_EMBD};
    EXPECT(file.read_error(m, t).find("output.weight") != std::string::npos, "reject a transposed output.weight");
  }

  {
    auto m = file.metadata();
    auto t = file.tensors(file.experts);
    t.erase("blk.0.attn_qkv_gate.weight");
    EXPECT(names(file.mismatches(m, t), "blk.0.attn_qkv_gate.weight is missing"), "require the packed GDN projection");
    t = file.tensors(file.experts);
    m["qwen4exp.ssm.time_step_rank"] = (int64_t)kKeyHeads;
    m["qwen4exp.ssm.inner_size"] = (int64_t)(kKeyHeads * Q_GDN_D);
    const auto bad = file.mismatches(m, t);
    EXPECT(names(bad, "blk.0.attn_qkv_gate.weight") && names(bad, "blk.0.ssm_beta_alpha.weight"),
           "both packed GDN projections must agree with the head counts");
  }

  {
    auto m = file.metadata();
    m["qwen4exp.expert_feed_forward_length"] = (int64_t)768;
    m["qwen4exp.expert_shared_feed_forward_length"] = (int64_t)768;
    auto t = file.tensors(file.experts, file.layers, 768);
    t["blk.0.ffn_down_exps.weight"].type = QT_Q4_K;
    t["blk.1.ffn_down_exps.weight"].type = QT_Q4_K;
    const auto s = read_shape(m, t);
    std::array<engine::shared::Group, 2> groups{{
        {.w = 1, .l1 = 1},
        {.g = 1, .w = 2, .l0 = 1, .l1 = file.layers, .ff_cut = 512},
    }};
    EXPECT(check_split(s, t, 2, groups).empty(), "three blocks fit one rank or two plus one");
    groups[1].ff_cut = 256;
    EXPECT(check_split(s, t, 2, groups).empty(), "one plus two");
    groups[1].ff_cut = 0;
    const auto bad = check_split(s, t, 2, groups);
    EXPECT(bad.size() == 1 && names(bad, "blk.1.ffn_down_exps.weight"), "only the pair needs to split blocks");
  }

  {
    auto m = file.metadata();
    m["qwen4exp.expert_feed_forward_length"] = (int64_t)256;
    m["qwen4exp.expert_shared_feed_forward_length"] = (int64_t)256;
    auto t = file.tensors(file.experts, file.layers, 256);
    t["blk.0.ffn_down_exps.weight"].type = QT_Q8_0;
    add(t, "blk.0.ffn_down_shexp.weight", {256, Q_EMBD});
    t["blk.0.ffn_down_shexp.weight"].type = QT_Q4_K;
    const auto s = read_shape(m, t);
    EXPECT(check_split(s, t, 1).empty(), "256 columns fit both down blocks on one card");
    const auto bad = check_split(s, t, 2);
    EXPECT(bad.size() == 1 && names(bad, "blk.0.ffn_down_shexp.weight"),
           "reject a split across a shared down quantization block");
  }

  {
    const auto t = file.tensors(file.experts);
    const auto s = read_shape(file.metadata(), t);
    EXPECT(names(check_split(s, t, 4), "card count 4"), "reject four cards for the decoder split");
    EXPECT(names(check_split(s, t, 0), "card count 0"), "reject zero cards before dividing");
  }

  {
    auto t = file.tensors(file.experts);
    auto &gate = t.at("blk.0.ffn_gate_exps.weight");
    auto &up = t.at("blk.0.ffn_up_exps.weight");
    gate.type = QT_Q4_K;
    gate.bytes = engine::ggml_type_bytes(gate.type, gate.elements());
    up.type = QT_Q5_K;
    up.bytes = engine::ggml_type_bytes(up.type, up.elements());
    const auto bad = file.mismatches(file.metadata(), t);
    EXPECT(bad.size() == 1 && names(bad, "blk.0.ffn_gate_exps.weight") && names(bad, "blk.0.ffn_up_exps.weight") &&
               names(bad, "Q4_K") && names(bad, "Q5_K"),
           "expert gate and up must use the same quantization type");
  }

  {
    auto m = file.metadata();
    const auto t = file.tensors(file.experts);
    EXPECT(read_shape(m, t).ple_hist() == 9, "released PLE history is nine positions");
    m["qwen4exp.ple.conv_kernel"] = (int64_t)3;
    EXPECT(names(file.mismatches(m, t), "ple.conv_kernel"), "reject a PLE convolution width of three");
  }

  {
    auto m = file.metadata();
    m["qwen4exp.context_length"] = (int64_t)0;
    EXPECT(names(file.mismatches(m, file.tensors(file.experts)), "context_length is 0"), "reject a zero trained context");
  }

  // Quantised rows use block bytes for the cut, both in the staging buffer and in the shard.
  {
    std::array<uint8_t, 5 * Q8_BLOCK> data{};
    data[3 * Q8_BLOCK] = 37;
    GgufTensor t{"pair", QT_Q8_0, {32, 5}, 1, 4096, data.size(), data.data()};
    const auto [a, b] = engine::qwen_family::split_weights(t, 32, 3, 2);
    EXPECT(a.rows() == 3 && a.offset == t.offset && a.bytes == 3 * Q8_BLOCK, "first projection");
    EXPECT(b.rows() == 2 && b.bytes == 2 * Q8_BLOCK && b.offset == t.offset + a.bytes && *b.data == 37,
           "second projection starts after the first one's quantised rows");
    try {
      engine::qwen_family::split_weights(t, 32, 1, 2);
      EXPECT(false, "incomplete row count accepted");
    } catch (const std::runtime_error &) {}
  }

  return 0;
}
