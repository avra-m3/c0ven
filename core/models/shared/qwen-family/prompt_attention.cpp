// Qwen prompt attention: stage KV, select blocks and record the short and long runs.
#include "models/shared/qwen-family/prompt_events.h"
#include "models/shared/qwen-family/prompt_products.h"

#include <algorithm>

namespace engine::qwen_family {

using namespace detail;
using namespace prompt_events;

void Runtime::record_prompt_attention(const PromptGemm &gemm, const Layer &Ly, PromptCard *peer,
                                      PromptAttention &attn) {
  auto &L = gemm.list;
  auto &card = gemm.card;
  auto &P = *card.pc;
  const uint32_t c = card.c, C = card.C, dev = card.dev, T = gemm.width, runs = attn.runs;
  const uint32_t pstride = ppos_run(), nb_max = opt_.max_ctx / shape_.idx_block;
  auto q4 = [&](const char *name) { return kernel(dev, prompt_module_, name); };
  auto *runs_p = pplan_ + 1;

  gemm(idleA, Ly.q, P.x16, P.Q);
  gemm(idleA, Ly.k, P.x16, P.K);
  gemm(idleA, Ly.v, P.x16, P.V);
  gemm(idleA, {Ly.idx_w, (shape_.idx_h + 1) * shape_.idx_d, shape_.embd}, P.xb, P.iq);
  const uint64_t plane = uint64_t(T) * card.nkv * shape_.kv_head_bytes();
  L.launch(q4("p_attn_prep"), {P.Q, P.K, P.V, Ly.qn, Ly.kn, card.nq, card.nkv, Ly.kc, Ly.vc, card.ptab, npp_,
                               runs_p, ppos_, pstride, P.qt, P.hp, kv_res_ ? P.kvst : nullptr,
                               kv_res_ ? P.kvst + plane : nullptr, Ly.where, yarn_fs_, yarn_low_, yarn_high_},
           card.nq + card.nkv, T, 1, shape_.att_key);
  if (kv_res_) {
    if (kv_staged_) {
      const auto slot = attn.flushes % 2;
      if (attn.flushes >= 2) L.wait({(*pevents_)[pev(kKvFlushDone, attn.pending[slot], c)]});
      L.copy(p_kv_flush_host_[dev][slot], P.kvst, 2 * plane, (*pevents_)[pev(kKvFlushReady, Ly.idx, c)]);
      attn.pending[slot] = Ly.idx;
      attn.flushes++;
    } else {
      L.launch(q4("p_kv_flush"), {P.kvst, P.kvst + plane, Ly.khost, Ly.vhost, card.ptab, npp_, card.nkv, runs_p},
               (T + 15) / 16, 1, 1, 256);
    }
  }

  // The indexer, split by position: each card scores its own blocks, the cards swap their best, both merge.
  const uint32_t nbl = (nb_max + C - 1) / C;
  L.launch(q4("p_idx_prep"),
           {P.iq, Ly.iqn, Ly.raw, card.ptab, npp_, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
           shape_.idx_h + 1, T, 1, shape_.idx_d);
  L.launch(q4("p_idx_pool"),
           {Ly.raw, card.ptab, npp_, Ly.ikn, Ly.pooled, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
           T / shape_.idx_block + 1, 1, runs, shape_.idx_d);
  L.launch(q4("p_idx_ksplit"), {Ly.pooled, card.ptab, npp_, nbl, runs_p, P.ikh, P.ikl, c, C}, nbl, 1, runs,
           shape_.idx_d);
  L.launch(q4("p_idx_qsplit"), {P.iq, P.iqh, P.iql}, T, 1, 1, shape_.idx_d);
  L.launch(kernel(dev, attn.module, "p_idx_score_xmx"),
           {P.iqh, P.iql, P.ikh, P.ikl, card.ptab, npp_, nbl, runs_p, P.scores, c, C},
           (nbl + kIdxXmxBlocks - 1) / kIdxXmxBlocks,
           (T + kIdxXmxRows - 1) / kIdxXmxRows, runs, 16 * kIdxXmxSg);
  L.launch(q4("p_idx_cand"), {P.scores, nbl, runs_p, P.blocks, P.bscores, P.cand, c, C}, T, 1, 1, 1024);
  const uint32_t *c0 = P.cand, *c1 = nullptr;
  if (C > 1) {
    uint32_t *dst = card.p2p ? peer->cand_peer : picand_ + (size_t)c * tmax_ * shape_.idx_cand();
    const uint32_t *other = card.p2p ? P.cand_peer : picand_ + (size_t)(1 - c) * tmax_ * shape_.idx_cand();
    L.copy(dst, P.cand, (size_t)T * shape_.idx_cand() * 4, (*pevents_)[pev(kIdx, Ly.idx, c)]);
    L.wait({(*pevents_)[pev(kIdx, Ly.idx, 1 - c)]});
    c0 = c == 0 ? P.cand : other;
    c1 = c == 0 ? other : P.cand;
  }
  if (attn.merge_scores)
    L.launch(q4("p_idx_merge"), {c0, c1, runs_p, P.merged, P.blocks, P.bscores, P.cells, P.ncells}, T, 1, 1, 1024);
  else
    L.launch(q4("p_idx_merge"), {c0, c1, runs_p, P.merged, P.blocks, P.cells, P.ncells}, T, 1, 1, 1024);

  if (kv_staged_) {
    L.launch(q4("p_short_pack"),
             {P.cells, P.ncells, runs_p, p_short_cells_[dev], p_short_ncells_[dev]},
             runs * PROMPT_SHORT_RUN, 1, 1, 256, 1, 1, (*pevents_)[pev(kKvShortCells, Ly.idx, c)]);
    L.wait({(*pevents_)[pev(kKvShortReady, Ly.idx, c)]});
    L.launch(kernel(dev, attn.module, "p_attn_rows_staged"),
             {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart,
              p_short_k_[dev], p_short_v_[dev]},
             card.nkv, runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
  } else {
    // The short runs attend from the 8-bit cache, all in one launch.
    L.launch(kernel(dev, attn.module, "p_attn_rows"),
             {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart, Ly.khost,
              Ly.vhost},
             card.nkv, runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
  }
  L.launch(kernel(dev, attn.module, "p_attn_rows_merge"), {P.Q, card.nq, P.ncells, runs_p, P.apart, P.o16},
           card.nq, runs * PROMPT_SHORT_RUN, 1, shape_.att_key);

  // kh and vh hold one sequence: each long run converts its own, then attends.
  const auto pa = kernel_layout::select_prompt_attn(lib_->arch(dev), card.nq, P.hp, kAttXmxSubGroups);
  for (uint32_t r = 0; r < runs; r++) {
    if (kv_staged_) {
      L.launch(q4("p_kv16_new"), {P.kvst, P.kvst + plane, card.nkv, runs_p + r, P.kh, P.vh},
               attn.new_kv_groups, std::min<uint32_t>(T, kKv16Groups), 1, 64);
      for (uint32_t ti = 0; ti < kv_tiles_; ti++) {
        const uint32_t tile_start = ti * kKvTileTokens, tile_cap = kKvTileTokens;
        L.wait({(*pevents_)[pev_kv_tile(false, Ly.idx, r, ti, c)]});
        L.launch(q4("p_kv16_tile"),
                 {p_kv_tile_k_[dev][ti % 2], p_kv_tile_v_[dev][ti % 2], card.nkv, runs_p + r,
                  tile_start, tile_cap, P.kh, P.vh},
                 1, std::min<uint32_t>(kKvTileTokens / KV_PAGE_CELLS, 2048u), 1, 64, 1, 1,
                 (*pevents_)[pev_kv_tile(true, Ly.idx, r, ti, c)]);
      }
    } else {
      L.launch(q4("p_kv16"), {Ly.kc, Ly.vc, card.ptab, npp_, card.nkv, runs_p + r, P.kh, P.vh, Ly.khost, Ly.vhost},
               1, kKv16Groups, 1, 64);
    }
    L.launch(kernel(dev, attn.module, "p_attn_xmx"),
             {P.qt, P.Q, P.kh, P.vh, card.nq, P.hp, card.nkv, P.cells, P.ncells, runs_p + r, P.o16}, 1,
             (T + pa.rows_per_wg - 1) / pa.rows_per_wg, 1, pa.local_x);
  }
}

}  // namespace engine::qwen_family
