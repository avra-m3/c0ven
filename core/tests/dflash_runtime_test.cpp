// Host tests for cross-family DFlash runtime helpers (core/models/shared/dflash_runtime.h).
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/nemochonk/dflash_shape.h"
#include "models/shared/dflash_runtime.h"

using namespace engine;
using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F>
void throws_any(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("expected exception");
}

struct MockList {
  uint32_t id = 0;
  std::vector<uint32_t> *log = nullptr;
  bool fail = false;
  void execute() {
    if (fail) throw std::runtime_error("simulated submission failure");
    log->push_back(id);
  }
  void synchronize() { log->push_back(id + 100); }
};

void write_synthetic_dflash(const std::filesystem::path &dir, const DflashShape &s) {
  std::filesystem::create_directories(dir);
  std::vector<std::pair<std::string, std::vector<uint64_t>>> specs;
  auto add = [&](const std::string &name, std::vector<uint64_t> shape) { specs.emplace_back(name, std::move(shape)); };
  add("fc.weight", {s.embd, s.feat_dim()});
  add("hidden_norm.weight", {s.embd});
  add("norm.weight", {s.embd});
  for (uint32_t l = 0; l < s.layers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    add(p + "input_layernorm.weight", {s.embd});
    add(p + "post_attention_layernorm.weight", {s.embd});
    add(p + "self_attn.q_norm.weight", {s.head_dim});
    add(p + "self_attn.k_norm.weight", {s.head_dim});
    add(p + "self_attn.q_proj.weight", {s.heads * s.head_dim, s.embd});
    add(p + "self_attn.k_proj.weight", {s.kv_heads * s.head_dim, s.embd});
    add(p + "self_attn.v_proj.weight", {s.kv_heads * s.head_dim, s.embd});
    add(p + "self_attn.o_proj.weight", {s.embd, s.heads * s.head_dim});
    add(p + "mlp.gate_proj.weight", {s.ff, s.embd});
    add(p + "mlp.up_proj.weight", {s.ff, s.embd});
    add(p + "mlp.down_proj.weight", {s.embd, s.ff});
    add(p + "attention_conv.base_kernel", {s.conv_base_elements()});
    add(p + "attention_conv.kernel_projection.weight", {s.kp_dim(), s.embd});
    add(p + "mlp_conv.base_kernel", {s.conv_base_elements()});
    add(p + "mlp_conv.kernel_projection.weight", {s.kp_dim(), s.embd});
  }
  std::string hdr = "{";
  uint64_t off = 0;
  std::vector<uint16_t> payload;
  for (size_t i = 0; i < specs.size(); i++) {
    if (i) hdr += ",";
    const auto &[name, shape] = specs[i];
    uint64_t elems = 1;
    hdr += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t d = 0; d < shape.size(); d++) {
      if (d) hdr += ",";
      hdr += std::to_string(shape[d]);
      elems *= shape[d];
    }
    const uint64_t bytes = elems * 2;
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
    const size_t base = payload.size();
    payload.resize(base + elems);
    for (size_t e = 0; e < elems; e++) payload[base + e] = static_cast<uint16_t>(0x3f80u + (i * 13 + e) % 64);
  }
  hdr += "}";
  const uint64_t hlen = hdr.size();
  std::ofstream out(dir / kDflashWeightsFile, std::ios::binary);
  out.write(reinterpret_cast<const char *>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size() * 2));
}

}  // namespace

int main() {
  // 1. Block validation.
  {
    const DfBlock dup[2] = {{0, 5, 10, 3}, {0, 8, 11, 2}};
    throws_any([&] { df_validate_blocks(dup, 4); });
    const DfBlock oob[1] = {{4, 5, 10, 3}};
    throws_any([&] { df_validate_blocks(oob, 4); });
    const DfBlock empty[1] = {{0, 5, 10, 0}};
    throws_any([&] { df_validate_blocks(empty, 4); });
    const DfBlock ok[2] = {{0, 5, 10, 3}, {1, 20, 11, 2}};
    const ValidatedDfBlocks v = df_validate_blocks(ok, 4);
    check(v.total_rows == 5 && v.head_rows == 3, "total and head block rows");
    // STEP_MAX_ROWS limit: exact fit allowed, one over rejected.
    const uint32_t per = STEP_MAX_RUN;
    const uint32_t nblk = STEP_MAX_ROWS / per;
    std::vector<DfBlock> full(nblk);
    for (uint32_t i = 0; i < nblk; i++) full[i] = {i, i * 10, 1, per};
    check(df_validate_blocks(full, nblk + 1).total_rows == nblk * per, "full row limit");
    if (nblk * per == STEP_MAX_ROWS) {
      full.push_back({nblk, 99, 1, 1});
      throws_any([&] { df_validate_blocks(full, nblk + 1); });
    }
  }

  // 2. End-to-end df_submit_pass with literal DflashBlockKey, vocab remapping, ties, and oversized top_n clamping.
  {
    const uint32_t cards = 2, slots = 2, max_cand = 2;
    const std::array<uint32_t, 2> first = {4, 10};
    const DfBlock blocks[2] = {{0, 5, 42, 3}, {1, 12, 99, 2}};
    DraftPlan bplan{};
    std::vector<std::pair<uint32_t, int32_t>> embedded;
    std::vector<uint32_t> exec_log;
    MockList ctx[2] = {{1, &exec_log}, {2, &exec_log}};
    MockList blk[2] = {{10, &exec_log}, {20, &exec_log}};
    bool prepared = false, no_ctx_flag = false;
    uint32_t seen_ctx_w = 0, ctx_lookups = 0, blk_lookups = 0;
    DflashBlockKey seen_blk_key{};

    std::vector<uint32_t> top_idx(cards * STEP_MAX_ROWS * max_cand, 0);
    std::vector<float> top_val(cards * STEP_MAX_ROWS * max_cand, 0.0f);
    std::vector<uint32_t> top_n(cards * STEP_MAX_ROWS, 0);
    for (uint32_t r = 0; r < 3; r++) {
      top_n[0 * STEP_MAX_ROWS + r] = r == 0 ? 99 : 2;  // oversized top_n must clamp to max_cand
      top_idx[(0 * STEP_MAX_ROWS + r) * max_cand + 0] = 20 + r;
      top_val[(0 * STEP_MAX_ROWS + r) * max_cand + 0] = 2.0f;
      top_idx[(0 * STEP_MAX_ROWS + r) * max_cand + 1] = 10 + r;
      top_val[(0 * STEP_MAX_ROWS + r) * max_cand + 1] = 0.5f;

      top_n[1 * STEP_MAX_ROWS + r] = 1;
      top_idx[(1 * STEP_MAX_ROWS + r) * max_cand + 0] = 10 + r;  // tie at logit 2.0 -> lower mapped token wins
      top_val[(1 * STEP_MAX_ROWS + r) * max_cand + 0] = 2.0f;
    }

    const DflashPassConfig cfg{cards, slots, 16, 777, true, first};
    DraftVocab subset, full;
    for (uint32_t i = 0; i <= 22; ++i) subset.ids.push_back(i * 10);
    auto view = [&](const DraftVocab &vocab) {
      return DflashCandidateView{vocab, cards, max_cand, top_idx.data(), top_val.data(), top_n.data()};
    };
    const auto out = df_submit_pass(
        cfg, 0, bplan, blocks, view(subset),
        [&](uint32_t row, int32_t tok) { embedded.emplace_back(row, tok); },
        [&](bool empty_ctx) {
          prepared = true;
          no_ctx_flag = empty_ctx;
        },
        [&](uint32_t c, uint32_t w) -> MockList & {
          ctx_lookups++;
          seen_ctx_w = w;
          return ctx[c];
        },
        [&](uint32_t c, DflashBlockKey key) -> MockList & {
          blk_lookups++;
          seen_blk_key = key;
          return blk[c];
        });

    check(prepared && no_ctx_flag, "prepare_events called with empty_ctx=true");
    check(ctx_lookups == 0 && blk_lookups == cards, "block list resolved once per card");
    check(seen_ctx_w == 0 && seen_blk_key == (DflashBlockKey{8, 4}), "literal block key {8, 4}");
    check(bplan.nrows == 5 && bplan.nhead == 3 && bplan.causal == 1, "block plan header");
    check(bplan.rows[0].lo == 4 && bplan.rows[3].lo == 10, "window lower bounds clamped by first[]");
    check(embedded.size() == 5 && embedded[0] == std::pair<uint32_t, int32_t>{0, 42} &&
              embedded[1] == std::pair<uint32_t, int32_t>{1, 777} &&
              embedded[3] == std::pair<uint32_t, int32_t>{3, 99} &&
              embedded[4] == std::pair<uint32_t, int32_t>{4, 777},
          "anchor and mask token embeddings");
    check(exec_log == std::vector<uint32_t>({20, 10, 110, 120}), "block-only card submit and sync order");
    check(out.size() == 2 && out[0].size() == 2 && out[1].size() == 1, "candidate shapes");
    check(out[0][0].size() == 2 && out[0][0][0].token == 100 && out[0][0][1].token == 200,
          "equal-logit tie break picks lower mapped token");
    check(out[1][0][0].token == 120 && out[1][0][1].token == 220, "second block merged candidates");

    // Nonzero context + blocks submits context before block on each card.
    exec_log.clear();
    ctx_lookups = blk_lookups = 0;
    const auto out2 = df_submit_pass(
        cfg, 3, bplan, blocks, view(full), [&](uint32_t, int32_t) {}, [&](bool) {},
        [&](uint32_t c, uint32_t w) -> MockList & {
          ctx_lookups++;
          seen_ctx_w = w;
          return ctx[c];
        },
        [&](uint32_t c, DflashBlockKey key) -> MockList & {
          blk_lookups++;
          seen_blk_key = key;
          return blk[c];
        });
    check(ctx_lookups == cards && blk_lookups == cards && seen_ctx_w == 4, "context + block widths");
    check(exec_log == std::vector<uint32_t>({2, 20, 1, 10, 110, 120}), "context+block submit and sync order");
    check(out2[0][0][0].token == 10 && out2[0][0][1].token == 20, "identity map tie break");

    // Context-only pass clears nhead/causal and skips fill_embed completely.
    DraftPlan cplan{};
    cplan.nhead = 7;
    cplan.causal = 1;
    const StepIn ctx_rows[2] = {{0, 1, 10}, {1, 2, 11}};
    df_fill_context_plan(cplan, ctx_rows, 2, slots);
    check(cplan.nrows == 2 && cplan.nhead == 0 && cplan.causal == 0, "context plan resets nhead and causal");
    bool embed_called = false;
    exec_log.clear();
    const auto out_ctx = df_submit_pass(
        cfg, 2, bplan, {}, view(full), [&](uint32_t, int32_t) { embed_called = true; }, [&](bool empty_ctx) {
          check(!empty_ctx, "nonempty context");
        },
        [&](uint32_t c, uint32_t w) -> MockList & {
          seen_ctx_w = w;
          return ctx[c];
        },
        [&](uint32_t c, DflashBlockKey) -> MockList & { return blk[c]; });
    check(!embed_called && out_ctx.empty() && seen_ctx_w == 2, "context-only skips embeddings");
    check(exec_log == std::vector<uint32_t>({2, 1, 101, 102}), "context-only submit and sync order");
  }

  {
    std::vector<uint32_t> log;
    MockList ctx[] = {{1, &log}, {2, &log}}, blk[] = {{10, &log, true}, {20, &log}};
    bool cancelled = false;
    throws_any([&] {
      df_execute(2, 1, 1, [&](uint32_t c) -> MockList & { return ctx[c]; },
                 [&](uint32_t c) -> MockList & { return blk[c]; },
                 [&](auto contexts, auto blocks) {
                   cancelled = contexts.size() == 2 && contexts[0] == ctx && contexts[1] == ctx + 1 &&
                               blocks.size() == 1 && blocks[0] == blk + 1;
                 });
    });
    check(cancelled && log == std::vector<uint32_t>({2, 20, 1}), "cancel only submitted DFlash lists");
  }

  // 3. Synthetic df_load_card test (2 layers, 2 cards, FP16 rings) + bad shape guards.
  {
    const auto dir = std::filesystem::temp_directory_path() / ("df_load_test." + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    constexpr DflashShape s{2, 64, 6, 2, 64, 192, 4, 2, 65, 10000.0f, 8, 1e-6f};
    check(s.tile_heads() == 3 && s.splits() == 3 && s.ring_len() == 96, "non-default split and tile");
    write_synthetic_dflash(dir, s);
    DflashFile file(dir, s);
    std::vector<std::unique_ptr<uint8_t[]>> allocs;
    auto upload = [&](const void *src, size_t bytes) -> void * {
      auto buf = std::make_unique<uint8_t[]>(bytes);
      if (src) std::memcpy(buf.get(), src, bytes);
      void *p = buf.get();
      allocs.push_back(std::move(buf));
      return p;
    };
    DflashCardBuffers first, d16;
    df_load_card(first, file, s, 0, 2, 2, upload);
    df_load_card(d16, file, s, 1, 2, 2, upload);
    check(!std::memcmp(first.fc, d16.fc, size_t(s.embd) * s.feat_dim() * 2), "shared DFlash weights differ");
    check(d16.nq == 3 && d16.nkv == 1 && d16.ff == 96 && d16.layers[0].rk && d16.layers[1].qkv && d16.bplan,
          "uint16 ring card load");
    // Bad conv_kernel_size and bad card rank rejected.
    DflashShape bad_conv = s;
    bad_conv.conv_kernel_size = 3;
    throws_any([&] { bad_conv.validate(); });
    throws_any([&] { df_load_card(d16, file, s, 2, 2, 2, upload); });
    throws_any([&] { df_load_card(d16, file, s, 0, 3, 2, upload); });
    std::filesystem::remove_all(dir);
  }

  {
    const auto dir = std::filesystem::temp_directory_path() / ("df_nano_test." + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::string valid = R"({"hidden_size":3072,"head_dim":128,"num_hidden_layers":5,"num_target_layers":72,
      "vocab_size":262144,"num_key_value_heads":2,"num_attention_heads":16,"intermediate_size":6144,
      "rope_parameters":{"rope_theta":10000},"rms_norm_eps":0.000001,"sliding_window":2048,"is_causal":true,
      "dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":2,"tap_mode":"readout",
      "mask_token_id":999,"target_layer_ids":[5,21,39,57,72]}})";
    std::ofstream(dir / kDflashConfigFile) << valid;
    const auto read = [&] {
      return nemochonk::read_dflash(dir.string(),
          "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", 3072, 262144);
    };
    const auto config = read();
    check(config.shape.feat_dim() == 15360 && config.shape.kp_dim() == 768 && config.shape.block_size == 16 &&
              config.target_layer_ids.back() == 72 && config.mask_token == 999, "Nano readout dimensions");
    for (const auto &[needle, replacement] : std::vector<std::pair<std::string, std::string>>{
             {"readout", "output"}, {"true", "false"}, {"999", "262144"}, {"5,21", "6,22"}, {"262144", "262143"},
             {"72,", "71,"}, {"block_size\":16", "block_size\":4"}}) {
      std::ofstream(dir / kDflashConfigFile) << std::string(valid).replace(valid.find(needle), needle.size(), replacement);
      throws_any(read);
    }
    auto alternate = valid;
    alternate.replace(alternate.find("999"), 3, "998");
    alternate.replace(alternate.find("true"), 4, "false");
    alternate.replace(alternate.find("block_size") + 12, 2, "8");
    std::ofstream(dir / kDflashConfigFile) << alternate;
    const auto noncausal = read();
    check(!noncausal.is_causal && noncausal.mask_token == 998, "Nano optional block mask and alternate mask token");
    std::string variant = valid;
    for (const auto &[key, value] : std::vector<std::pair<std::string, std::string>>{
             {"layers\":5", "layers\":3"}, {"5,21,39,57,72", "5,39,72"}, {"6144", "4096"}, {"128", "64"},
             {"heads\":16", "heads\":12"}, {"heads\":2", "heads\":4"}, {"2048", "513"}})
      variant.replace(variant.find(key), key.size(), value);
    std::ofstream(dir / kDflashConfigFile) << variant;
    const auto shape = read().shape;
    check(shape.layers == 3 && shape.feat_dim() == 9216 && shape.ff == 4096 && shape.tile_heads() == 3 &&
              shape.heads == 12 && shape.kv_heads == 4 && shape.head_dim == 64 && shape.ring_len() == 544,
          "alternate geometry");
    std::filesystem::remove_all(dir);
  }
  {
    DraftPlan ctx{};
    const StepIn steps[] = {{0, 10, 0}, {0, 11, 1}, {0, 12, 2}, {1, 31, 3}, {1, 32, 4}};
    const ConfirmedRun confirmed[] = {{{0, 1}, 3, 1, 6}, {{1, 1}, 6, 2, 8}};
    const TargetRows view{RowSource::decode, 3, steps};
    auto unexpected = [](auto...) { throw std::runtime_error("unexpected DFlash subpass"); };
    df_gather_context(ctx, view, confirmed, 8, 128, unexpected, unexpected);
    check(ctx.nrows == 3 && ctx.rows[0].row0 == 3 && ctx.rows[1].row0 == 6 && ctx.rows[2].row0 == 7 &&
              ctx.rows[1].slot == 1 && ctx.rows[2].pos == 32, "rejected suffix skipped in captured readouts");
    throws_any([&] { df_gather_context(ctx, view, confirmed, 7, 128, unexpected, unexpected); });

    std::vector<StepIn> rows(278);
    for (uint32_t i = 0; i < rows.size(); i++) rows[i] = {i < 263 ? 0u : 1u, i + 90, 42};
    const ConfirmedRun suffixes[] = {{{0, 1}, 50, 263, 6}, {{1, 1}, 313, 15, 8}};
    uint32_t projected = 0, flushed = 0;
    df_gather_context(ctx, {RowSource::prompt, 50, rows}, suffixes, 328, 128,
        [&](uint32_t src, uint32_t n, const StepIn &start) {
          check(src == 50 + projected && n == 128 && start.pos == projected + 90, "contiguous GEMM tile");
          projected += n;
        },
        [&] {
          check(ctx.nrows == STEP_MAX_ROWS && ctx.rows[0].row0 == 306 && ctx.rows[7].slot == 1, "packed tail");
          flushed += ctx.nrows;
        });
    check(projected == 256 && flushed == 16 && ctx.nrows == 6 && ctx.rows[5].row0 == 327,
          "prompt tiles and tail cover each row once");
  }

  std::printf("dflash_runtime_test: ok\n");
  return 0;
}
