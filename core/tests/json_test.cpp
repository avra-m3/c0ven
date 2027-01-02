// Level 1 (docs/TESTING.md): the JSON reader (util/json.h) and DFlash 2's config.json as read_df_config takes it
// (models/shared/qwen-family/dflash.cpp), from written files. No card.
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "load/safetensors.h"
#include "models/qwen4exp/model.h"
#include "models/shared/dflash_loader.h"
#include "test_util.h"
#include "util/json.h"

using engine::Json;
using engine::parse_json;

namespace {

bool throws(const std::string &text) {
  try {
    parse_json(text);
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

// The config.json incoai/Qwen3.8-Flash-Next-DFlash2 publishes, trimmed to the values the core reads and a few it
// does not.
std::string config(const std::string &hidden) {
  return R"({"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8, "conv_group_size": 16,
    "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15, 25, 35, 45]},
    "head_dim": 128, "hidden_size": )" + hidden + R"(, "intermediate_size": 7680,
    "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8, "pad_token_id": null,
    "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "sliding_window": 2048, "tie_word_embeddings": false, "use_sliding_window": true})";
}

}  // namespace

int main() {
  {
    const Json v = parse_json(R"( {"a": [1, -2.5e3, true, false, null], "b": {"c": "x\"\n\u0041"}, "d": []} )");
    EXPECT(v.at("a").array.size() == 5, "the array's values");
    EXPECT(v.at("a").array[1].number == -2500 && v.at("a").array[2].boolean && !v.at("a").array[3].boolean,
           "numbers and booleans");
    EXPECT(v.at("a").array[4].kind == Json::Kind::Null, "null");
    EXPECT(v.at("b").at("c").string == "x\"\nA", "a string's escapes");
    EXPECT(v.at("d").kind == Json::Kind::Array && v.at("d").array.empty(), "an empty array");
    EXPECT(v.find("e") == nullptr && v.at("a").find("x") == nullptr, "find of a missing member");
  }
  EXPECT(throws("{\"a\": 1,}"), "a trailing comma");
  EXPECT(throws("[1] 2"), "text after the value");
  EXPECT(throws("{\"a\": \"\\u00e9\"}"), "an escape past ASCII");
  EXPECT(throws("[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["), "nesting past 64");
  {
    bool dup = false;
    try {
      parse_json(R"({"a": 1, "a": 2})", true);
    } catch (const std::runtime_error &) {
      dup = true;
    }
    EXPECT(dup, "duplicate key rejected");
  }

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("json_test." + std::to_string(getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  auto write = [&](const std::string &name, const std::string &text) { std::ofstream(dir / name) << text; };
  auto write_st = [&](const std::string &hdr, const std::vector<char> &payload) {
    const uint64_t hlen = hdr.size();
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char *>(&hlen), 8);
    f.write(hdr.data(), std::streamsize(hdr.size()));
    if (!payload.empty()) f.write(payload.data(), std::streamsize(payload.size()));
  };
  auto open_fds = [] {
    int n = 0;
    for (int i = 0; i < 1024; ++i) n += ::fcntl(i, F_GETFD) != -1;
    return n;
  };
  auto expect_throws = [](auto fn, const char *why) {
    bool refused = false;
    try {
      fn();
    } catch (const std::runtime_error &) {
      refused = true;
    }
    EXPECT(refused, "%s", why);
  };
  {
    using engine::shared::DraftDirKind;
    using engine::shared::classify_draft_dir;
    EXPECT(classify_draft_dir(dir.string()) == DraftDirKind::none, "empty dir kind");
    EXPECT(!engine::shared::is_dflash_dir(dir.string()), "an empty directory");
    write("mtp-manifest.json", "{}");
    EXPECT(classify_draft_dir(dir.string()) == DraftDirKind::mtp, "mtp-only kind");
    EXPECT(!engine::shared::is_dflash_dir(dir.string()), "mtp-only directory");
    write("config.json", config("2560"));
    EXPECT(classify_draft_dir(dir.string()) == DraftDirKind::dflash_partial, "config-only kind");
    expect_throws([&] { engine::shared::is_dflash_dir(dir.string()); }, "config.json without the weights");
    std::filesystem::remove(dir / "config.json");
    write("model.safetensors", "");
    EXPECT(classify_draft_dir(dir.string()) == DraftDirKind::dflash_partial, "weights-only with mtp manifest");
    expect_throws([&] { engine::shared::is_dflash_dir(dir.string()); }, "weights without config.json");
    write("config.json", config("2560"));
    EXPECT(classify_draft_dir(dir.string()) == DraftDirKind::dflash, "both files kind");
    EXPECT(engine::shared::is_dflash_dir(dir.string()), "both files");
    std::filesystem::remove(dir / "mtp-manifest.json");
    const auto c = engine::qwen4exp::read_df_config(dir.string());
    EXPECT(c.mask_token == 248077, "the mask token");
    EXPECT(c.targets[0] == 5 && c.targets[4] == 45, "the layers it reads");
  }
  {
    write("config.json", config("4096"));
    EXPECT(engine::qwen4exp::read_df_config(dir.string()).shape.embd == 4096, "hidden size from config");

    // Strict object lookup and exact integer validation (no flattening, no null stripping, no truncation).
    write("config.json", R"({"dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2048, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000, "hidden_size": 2560},
      "sliding_window": 2048})");
    EXPECT(engine::qwen4exp::read_df_config(dir.string()).shape.embd == 2048, "ignore shadowed hidden_size");

    write("config.json", R"({"dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15, null, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    expect_throws([&] { engine::qwen4exp::read_df_config(dir.string()); }, "null inside target_layer_ids");

    write("config.json", R"({"dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": [248077], "target_layer_ids": [5, 15, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    expect_throws([&] { engine::qwen4exp::read_df_config(dir.string()); }, "single-element array mask_token_id");

    write("config.json", R"({"dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 1.5, "target_layer_ids": [5, 15, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    expect_throws([&] { engine::qwen4exp::read_df_config(dir.string()); }, "fractional mask_token_id");

    write("config.json", R"({"dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15.5, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    expect_throws([&] { engine::qwen4exp::read_df_config(dir.string()); }, "fractional target_layer_ids");

    write("config.json", R"({"is_causal": 1, "dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    expect_throws([&] { engine::qwen4exp::read_df_config(dir.string()); }, "integer is_causal");

    write("config.json", R"({"is_causal": true, "dflash_config": {"block_size": 8, "conv_group_size": 16,
      "conv_kernel_size": 2, "mask_token_id": 248077, "target_layer_ids": [5, 15, 25, 35, 45]},
      "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000},
      "sliding_window": 2048})");
    EXPECT(engine::qwen4exp::read_df_config(dir.string()).is_causal, "Flash-Next lost the causal mask");
  }
  {
    write("config.json", config("2560"));
    const auto plain = engine::shared::read_dflash_config(dir.string()).shape;
    auto selected = plain;
    selected.selector_rank = 1;
    selected.selector_top_k = 2;
    selected.target_vocab = 3;
    const std::string hdr = R"({"candidate_selector.predecessor_codebook":{"dtype":"BF16","shape":[3,1],"data_offsets":[0,6]},
      "candidate_selector.successor_codebook.weight":{"dtype":"BF16","shape":[3,1],"data_offsets":[6,12]},
      "candidate_selector.hidden_projection.weight":{"dtype":"BF16","shape":[1,2560],"data_offsets":[12,5132]}})";
    write_st(hdr, std::vector<char>(5132));
    using engine::shared::DflashFile;
    EXPECT(DflashFile(dir.string(), selected).tensor("candidate_selector.successor_codebook", 3).size() == 3,
           "selector codebook alias");
    expect_throws([&] { DflashFile file(dir.string(), plain); }, "selector without config");
    write_st("{}", {});
    expect_throws([&] { DflashFile file(dir.string(), selected); }, "missing selector");
    // FD lifetime on rejected empty header and transposed projection.
    const int fds_before = open_fds();
    write("model.safetensors", "");
    for (int i = 0; i < 5; i++)
      expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), "fc.weight", 4); }, "empty safetensors");
    EXPECT(open_fds() == fds_before, "FD leaked on empty safetensors header");

    // Transposed q_proj with exact matching byte count (4096 * 2560 * 2).
    const std::string qkey = "layers.0.self_attn.q_proj.weight";
    const std::string qhdr = "{\"" + qkey + R"(":{"dtype":"BF16","shape":[2560,4096],"data_offsets":[0,20971520]}})";
    {
      const uint64_t hlen = qhdr.size();
      std::ofstream f(dir / "model.safetensors", std::ios::binary);
      f.write(reinterpret_cast<const char *>(&hlen), 8);
      f.write(qhdr.data(), std::streamsize(qhdr.size()));
      f.seekp(20971520 - 1, std::ios::cur).put('\0');
    }
    for (int i = 0; i < 5; i++)
      expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), qkey, 4096 * 2560); },
                    "transposed qwen4exp q_proj");
    EXPECT(open_fds() == fds_before, "FD leaked on transposed projection");

    // Malformed safetensors headers: duplicate key, reversed offsets, out-of-bounds offset, shape/byte mismatch.
    write_st(R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})",
             std::vector<char>(4, 0));
    expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), "w", 2); }, "duplicate tensor key");
    write_st(R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[4,0]}})", std::vector<char>(8, 0));
    expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), "w", 2); }, "reversed offsets");
    write_st(R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,16]}})", std::vector<char>(4, 0));
    expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), "w", 2); }, "out-of-bounds offset");
    write_st(R"({"w":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})", std::vector<char>(4, 0));
    expect_throws([&] { engine::qwen_family::read_df_tensor(dir.string(), "w", 2); }, "shape byte mismatch");
    EXPECT(open_fds() == fds_before, "FD leaked on malformed safetensors headers");
  }
  {
    std::filesystem::remove(dir / "model.safetensors");
    write("mtp-manifest.json", "{}");
    write("dflash-manifest.json", "{}");
    EXPECT(engine::shared::classify_draft_dir(dir.string()) == engine::shared::DraftDirKind::dflash_legacy,
           "legacy manifest takes precedence over mtp");
    expect_throws([&] { engine::shared::is_dflash_dir(dir.string()); }, "the split layout");
  }
  {
    const auto st_dir = dir / "st";
    std::filesystem::create_directories(st_dir);
    std::ofstream(st_dir / "params.json") << R"({"vocab_size": 32})";
    std::ofstream(st_dir / "consolidated.safetensors.index.json")
        << R"({"metadata": {"total_size": 8}, "weight_map": {"w": "consolidated-00001.safetensors"}})";
    const std::string hdr = R"({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}})";
    const uint64_t hlen = hdr.size();
    {
      std::ofstream f(st_dir / "consolidated-00001.safetensors", std::ios::binary);
      f.write(reinterpret_cast<const char *>(&hlen), 8);
      f.write(hdr.data(), std::streamsize(hdr.size()));
      const char payload[8]{};
      f.write(payload, 8);
    }
    const engine::SafetensorsSource src(st_dir);
    EXPECT(src.params.at("vocab_size").number == 32, "safetensors params.json");
    const auto st = src.read();
    EXPECT(st.paths.size() == 1 && st.tensors.size() == 1, "safetensors shard and tensor");
    EXPECT(st.tensors.at("w").dtype == "BF16" && st.tensors.at("w").span.bytes == 8, "safetensors header");
  }
  std::filesystem::remove_all(dir);

  std::printf("json_test: ok\n");
  return 0;
}
