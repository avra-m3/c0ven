// Host tests for cross-family DFlash runtime helpers (core/models/shared/dflash_runtime.h).
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "models/shared/dflash_runtime.h"

using namespace engine;
using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F>
void throws_runtime(F f) {
  try {
    f();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("expected runtime_error");
}

struct MockList {
  uint32_t id = 0;
  std::vector<uint32_t> *log = nullptr;
  void execute() { log->push_back(id); }
  void synchronize() { log->push_back(id + 100); }
};

}  // namespace

int main() {
  // 1. Block validation.
  {
    const DfBlock dup[2] = {{0, 5, 10, 3}, {0, 8, 11, 2}};
    throws_runtime([&] { df_validate_blocks(dup, 4); });
    const DfBlock oob[1] = {{4, 5, 10, 3}};
    throws_runtime([&] { df_validate_blocks(oob, 4); });
    const DfBlock empty[1] = {{0, 5, 10, 0}};
    throws_runtime([&] { df_validate_blocks(empty, 4); });
    const DfBlock ok[2] = {{0, 5, 10, 3}, {1, 20, 11, 2}};
    check(df_validate_blocks(ok, 4) == 5, "total block rows");
  }

  // 2. End-to-end df_submit_pass with embedding hook, vocab remapping, and multi-card merge.
  {
    const uint32_t cards = 2, slots = 2, max_cand = 2;
    const std::array<uint32_t, 2> first = {0, 10};
    const DfBlock blocks[2] = {{0, 5, 42, 3}, {1, 12, 99, 2}};
    DraftPlan bplan{};
    std::vector<std::pair<uint32_t, int32_t>> embedded;
    std::vector<uint32_t> exec_log;
    MockList ctx[2] = {{1, &exec_log}, {2, &exec_log}};
    MockList blk[2] = {{10, &exec_log}, {20, &exec_log}};
    bool prepared = false, no_ctx_flag = false;
    uint32_t seen_ctx_w = 0, seen_blk_key = 0;

    std::vector<uint32_t> top_idx(cards * STEP_MAX_ROWS * max_cand, 0);
    std::vector<float> top_val(cards * STEP_MAX_ROWS * max_cand, 0.0f);
    std::vector<uint32_t> top_n(cards * STEP_MAX_ROWS, 0);
    // 3 head rows total: 2 for block 0, 1 for block 1.
    for (uint32_t r = 0; r < 3; r++) {
      top_n[0 * STEP_MAX_ROWS + r] = 2;
      top_idx[(0 * STEP_MAX_ROWS + r) * max_cand + 0] = 10 + r;
      top_val[(0 * STEP_MAX_ROWS + r) * max_cand + 0] = 1.0f;
      top_idx[(0 * STEP_MAX_ROWS + r) * max_cand + 1] = 20 + r;
      top_val[(0 * STEP_MAX_ROWS + r) * max_cand + 1] = 0.5f;

      top_n[1 * STEP_MAX_ROWS + r] = 1;
      top_idx[(1 * STEP_MAX_ROWS + r) * max_cand + 0] = 30 + r;
      top_val[(1 * STEP_MAX_ROWS + r) * max_cand + 0] = 2.0f;
    }

    const auto out = df_submit_pass(
        cards, slots, 16, 777, true, first, 0, bplan, blocks, max_cand, top_idx.data(), top_val.data(), top_n.data(),
        [&](uint32_t row, int32_t tok) { embedded.emplace_back(row, tok); },
        [&](bool empty_ctx) {
          prepared = true;
          no_ctx_flag = empty_ctx;
        },
        [&](uint32_t c, uint32_t w) -> MockList & {
          seen_ctx_w = w;
          return ctx[c];
        },
        [&](uint32_t c, uint32_t key) -> MockList & {
          seen_blk_key = key;
          return blk[c];
        },
        [](uint32_t raw) { return (int32_t)(raw * 10); });

    check(prepared && no_ctx_flag, "prepare_events called with empty_ctx=true");
    check(seen_ctx_w == 0 && seen_blk_key == df_block_key(8, 4), "block key for nb=5, nhead=3");
    check(bplan.nrows == 5 && bplan.nhead == 3 && bplan.causal == 1, "block plan header");
    check(embedded.size() == 5 && embedded[0] == std::pair<uint32_t, int32_t>{0, 42} &&
              embedded[1] == std::pair<uint32_t, int32_t>{1, 777} &&
              embedded[3] == std::pair<uint32_t, int32_t>{3, 99} &&
              embedded[4] == std::pair<uint32_t, int32_t>{4, 777},
          "anchor and mask token embeddings");
    check(exec_log == std::vector<uint32_t>({20, 10, 110, 120}), "block-only card submit and sync order");
    check(out.size() == 2 && out[0].size() == 2 && out[1].size() == 1, "candidate shapes");
    check(out[0][0].size() == 2 && out[0][0][0].token == 300 && out[0][0][1].token == 100,
          "merged, mapped, sorted top-2 candidates");
    check(out[1][0][0].token == 320 && out[1][0][1].token == 120, "second block merged candidates");
  }

  std::printf("dflash_runtime_test: ok\n");
  return 0;
}
