// Raw MTP binding and its per-card layout, with sparse files sized from the published manifest. No card.
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "gguf.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/shape.h"
#include "models/shared/qwen-family/mtp_shape.h"
#include "test_util.h"
#include "util/json.h"

namespace fs = std::filesystem;
using engine::qwen4exp::Shape;

namespace {

void raw(const fs::path &file, uint64_t size) {
  std::ofstream(file).close();
  fs::resize_file(file, size);
}

void sparse_gguf(const fs::path &path, const std::map<std::string, engine::GgufTensor> &tensors) {
  auto *ctx = ggml_init({1 << 20, nullptr, true});
  auto *file = gguf_init_empty();
  gguf_set_val_str(file, "general.architecture", "qwen4exp");
  gguf_set_val_u32(file, "qwen4exp.block_count", 49);
  gguf_set_val_u32(file, "qwen4exp.nextn_predict_layers", 1);
  for (const auto &[name, t] : tensors) {
    const std::vector<int64_t> dims(t.shape.begin(), t.shape.end());
    auto *tensor = ggml_new_tensor(ctx, (ggml_type)t.type, (int)dims.size(), dims.data());
    ggml_set_name(tensor, name.c_str());
    gguf_add_tensor(file, tensor);
  }
  EXPECT(gguf_write_to_file(file, path.c_str(), true), "write %s", path.c_str());
  const auto last = gguf_get_n_tensors(file) - 1;
  fs::resize_file(path, fs::file_size(path) + gguf_get_tensor_offset(file, last) + gguf_get_tensor_size(file, last));
  gguf_free(file);
  ggml_free(ctx);
}

template <class F>
bool refused(F f, const std::string &reason) {
  try {
    f();
  } catch (const std::runtime_error &e) {
    return std::string(e.what()).find(reason) != std::string::npos;
  }
  return false;
}

}  // namespace

int main(int argc, char **argv) {
  EXPECT(argc == 2, "needs the MTP manifest");
  std::ifstream f(argv[1]);
  const std::string text(std::istreambuf_iterator<char>(f), {});
  const auto published = engine::parse_json(text);
  char tmp[] = "/tmp/mtp-shape-XXXXXX";
  EXPECT(::mkdtemp(tmp), "mkdtemp");
  const fs::path dir(tmp), manifest = dir / "mtp-manifest.json";
  for (const auto &[name, t] : published.object)
    if (name.find(".indexer.") == std::string::npos) raw(dir / name, (uint64_t)t.at("bytes").number);
  std::ofstream(manifest) << text;
  Shape target{};
  target.embd = Q_EMBD;
  target.layers = 48;
  target.hc = Q_HC;
  target.hc_lr = Q_HC_LR;
  target.att_h = Q_ATT_H;
  target.att_kv = Q_ATT_KV;
  target.att_key = Q_ATT_D;
  target.idx_topk = Q_IDX_TOPK;
  target.idx_block = Q_IDX_BLOCK;
  target.used = Q_USED;
  target.ff = 640;
  target.experts = 256;
  target.vocab = 1000;
  std::map<std::string, engine::GgufTensor> tensors;
  for (const char *name : {"token_embd.weight", "output.weight"}) tensors[name].shape = {target.embd, target.vocab};
  auto bind = [&] { return read_mtp_shape(tmp, target, tensors, engine::qwen4exp::module); };
  const auto full = bind();
  EXPECT(full.experts == 512 && full.module == "qwen4exp", "the target does not select the MTP router");
  EXPECT(full.elements.size() == 28, "the three indexer weights are unused");
  std::ofstream(manifest) << R"({"source":"checkpoint",)" << text.substr(text.find('{') + 1);
  EXPECT(bind().elements == full.elements, "the source shard identity is not a tensor");
  const std::string mlp = "mtp.layers.0.mlp.";
  const fs::path gu = dir / (mlp + "experts.gate_up_proj"), down = dir / (mlp + "experts.down_proj");
  const auto good = fs::file_size(gu);
  for (const auto n : {good - 2, good + 2}) {
    fs::resize_file(gu, n);
    EXPECT(refused(bind, "experts.gate_up_proj"), "wrong expert byte count");
  }
  fs::resize_file(gu, good);
  {
    std::ofstream swapped(manifest);
    swapped << "{";
    bool comma = false;
    for (const auto &[name, t] : published.object) {
      if (comma) swapped << ",";
      comma = true;
      auto axes = t.at("shape").array;
      if (name == "mtp.layers.0.self_attn.q_proj.weight") std::reverse(axes.begin(), axes.end());
      swapped << '\"' << name << "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t i = 0; i < axes.size(); i++) swapped << (i ? "," : "") << (uint64_t)axes[i].number;
      swapped << "]}";
    }
    swapped << "}";
  }
  EXPECT(refused(bind, "manifest's dtype or shape"), "same bytes, wrong axes");

  fs::remove(manifest);  // the native raw reader also accepts a directory without a planning manifest
  for (const auto &path : {gu, down, dir / (mlp + "gate.weight")}) fs::resize_file(path, fs::file_size(path) / 2);
  target.experts = 512;
  const auto small = bind();
  EXPECT(small.experts == 256 && small.module == "qwen4exp_e256", "the smaller head selects its own module");
  for (const auto *s : {&full, &small})
    for (const uint32_t cards : {1u, 2u}) {
      const auto layout = s->split(cards);
      EXPECT(layout.nq == 24 / cards && layout.nkv == 2 / cards && layout.ff == 640 / cards, "card's rows");
      EXPECT(layout.up_off == 921600 / cards && layout.down_off == 1843200 / cards, "IQ4_NL offsets");
      EXPECT(layout.slot_bytes == 2764800 / cards && layout.kv_cell_bytes == 544 / cards, "slot and Q8 KV");
    }
  auto narrow = small;
  narrow.ff = 704;  // 352 values per card leave half a BF16 work-group
  EXPECT(narrow.split(1).ff == 704 && refused([&] { narrow.split(2); }, "expert width"), "misaligned split");
  EXPECT(refused([&] { full.split(3); }, "does not split"), "unsupported card count");
  tensors["token_embd.weight"].shape[1]--;
  EXPECT(refused(bind, "token_embd.weight"), "borrowed vocabulary");
  tensors["token_embd.weight"].shape[1]++;
  target.ff = 512;
  EXPECT(refused(bind, "scratch"), "borrowed feed-forward scratch");
  target.ff = 640;
  for (const auto &path : {gu, down, dir / (mlp + "gate.weight")})
    fs::resize_file(path, fs::file_size(path) / 256 * 383);
  const auto partial = bind();
  EXPECT(partial.experts == 383 && partial.module == "qwen4exp", "partial expert batch");
  fs::resize_file(dir / (mlp + "gate.weight"), 9ull * target.embd * 2);
  EXPECT(refused(bind, "below expert_used_count"), "too few MTP router rows");


  const auto borrowed = tensors;
  // Embedded NextN block in a qwen4exp GGUF at blk.48.*.
  std::map<std::string, engine::GgufValue> meta;
  meta["qwen4exp.nextn_predict_layers"] = (int64_t)1;
  const uint32_t e = Q_EMBD, h = Q_HC * e, lr = Q_HC_LR, heads = Q_ATT_H, kv = Q_ATT_KV, d = Q_ATT_D, ff = 640,
                 exp = 512;
  auto add = [&](const std::string &suffix, std::vector<uint64_t> shape, uint32_t type) {
    const std::string name = "blk.48." + suffix;
    engine::GgufTensor t;
    t.name = name;
    t.type = type;
    t.shape = std::move(shape);
    tensors[name] = std::move(t);
  };
  add("nextn.enorm.weight", {e}, QT_F32);
  add("nextn.hnorm.weight", {h}, QT_F32);
  add("nextn.eh_proj.weight", {2 * e, e}, QT_BF16);
  add("nextn.hc_head_norm.weight", {h}, QT_F32);
  add("nextn.hc_head_down.weight", {h, lr}, QT_BF16);
  add("nextn.hc_head_up.weight", {lr, h}, QT_BF16);
  for (const std::string k : {"hc_attn_", "hc_ffn_"}) {
    add(k + "norm.weight", {h}, QT_F32);
    add(k + "down.weight", {h, lr}, QT_BF16);
    add(k + "inject.weight", {h, Q_HC}, QT_BF16);
    add(k + "up.weight", {lr, h}, QT_BF16);
  }
  add("attn_q.weight", {e, 2 * heads * d}, QT_Q6_K);
  add("attn_k.weight", {e, kv * d}, QT_Q6_K);
  add("attn_v.weight", {e, kv * d}, QT_Q6_K);
  add("attn_output.weight", {heads * d, e}, QT_Q6_K);
  add("attn_q_norm.weight", {d}, QT_F32);
  add("attn_k_norm.weight", {d}, QT_F32);
  add("ffn_gate_inp.weight", {e, exp}, QT_BF16);
  add("ffn_gate_inp_shexp.weight", {e}, QT_BF16);
  add("ffn_gate_shexp.weight", {e, ff}, QT_Q5_K);
  add("ffn_up_shexp.weight", {e, ff}, QT_IQ4_XS);
  add("ffn_down_shexp.weight", {ff, e}, QT_IQ4_NL);
  add("ffn_gate_exps.weight", {e, ff, exp}, QT_IQ3_S);
  add("ffn_up_exps.weight", {e, ff, exp}, QT_IQ3_S);
  add("ffn_down_exps.weight", {ff, e, exp}, QT_IQ4_NL);

  const auto gfull = read_gguf_mtp_shape(target, meta, tensors, engine::qwen4exp::module);
  EXPECT(gfull.gguf_layer == 48u && gfull.gu_type == QT_IQ3_S && gfull.down_type == QT_IQ4_NL, "GGUF MTP types");
  EXPECT(gfull.module == "qwen4exp" && gfull.experts == exp, "GGUF MTP module");
  for (const uint32_t cards : {1u, 2u}) {
    const auto layout = gfull.split(cards);
    const uint64_t gmat = (uint64_t)e * (ff / cards) / 256 * 110;
    const uint64_t dmat = (uint64_t)e * (ff / cards) / 32 * 18;
    const uint64_t ga = (gmat + 255) & ~255ull, da = (dmat + 255) & ~255ull;
    EXPECT(layout.up_off == ga && layout.down_off == 2 * ga && layout.slot_bytes == 2 * ga + da, "GGUF split layout");
  }

  sparse_gguf(dir / "decoder.gguf", borrowed);
  const engine::GgufModel model((dir / "decoder.gguf").string());
  const auto path = dir / "mtp.gguf";
  auto open_head = [&] { return open_mtp_shape(path.string(), target, model, engine::qwen4exp::module); };
  for (bool shared : {false, true}) {
    if (shared)
      for (const auto &[name, _] : borrowed) tensors.erase(name);
    sparse_gguf(path, tensors);
    const auto head = open_head();
    const auto files = engine::qwen_family::weight_files(model, head);
    EXPECT(files.size() == 2 && files[1] == path, "MTP shards follow the decoder");
    EXPECT(head.split(2).slot_bytes == gfull.split(2).slot_bytes, "standalone MTP slots");
    for (const auto &[name, t] : head.companion_tensors)
      EXPECT(name.starts_with("blk.48.") && t.shard == 1 && !t.data, "bad MTP descriptor: %s", name.c_str());
    EXPECT(head.companion_tensors.contains("blk.48.nextn.eh_proj.weight"), "standalone projection");
  }
  tensors["blk.0.attn_q.weight"] = tensors.at("blk.48.attn_q.weight");
  sparse_gguf(path, tensors);
  EXPECT(refused(open_head, "another decoder"), "selected a foreign decoder as an MTP companion");
  fs::remove_all(dir);
  std::puts("mtp_shape_test: ok");
  return 0;
}
