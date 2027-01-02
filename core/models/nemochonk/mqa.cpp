#include "models/nemochonk/mqa.h"
#include "models/nemochonk/gemm.h"
#include "models/nemochonk/rows.h"

#include <stdexcept>
#include <string>

namespace engine::nemochonk {

namespace {
// A draft cell written by a short commit can fall inside a full GEMM tile on replay.
// Accumulate its key, value and index in GEMM order, with no split across K.
void project(ze::List &list, const MQA &m, const std::string &name, uint32_t rows, const uint32_t *counts,
             const uint32_t *ntok, uint32_t n, uint32_t k, const uint16_t *x, uint16_t *dest,
             bool draft_cell = false) {
  auto *w = (m.card ? m.weights.trunk1 : m.weights.trunk).at(name);
  project_bf16(list, m.lib, m.card, w, n, k, rows, counts, ntok, x, nullptr, n, dest, 0u, nullptr, draft_cell);
}
}  // namespace

void MQA::store_index(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos,
                      uint32_t slot, const uint16_t *input, Cache cache, uint16_t *index_cache, IndexScratch s,
                      const StepPlan *step, const uint32_t *ntok) const {
  const auto prefix = layer_prefix(layer) + "attention.indexer.";
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  const uint32_t cards = weights.trunk1.empty() ? 1 : 2;
  project(list, *this, prefix + "wk.weight", rows, counts, ntok, 128, E, input, s.key, layer == draft_layer);
  list.launch(lib.get(card, "index_bf16", "index_norm"),
              {s.key, trunk.at(prefix + "k_norm.weight"), trunk.at(prefix + "k_norm.bias"),
               128u, index_cache, cache.pages, cache.npp, slot, pos, cards, card, step,
               cache.host_index, cache.resident, cache.physical}, rows, 1, 1, 128);
}

void MQA::select(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos, uint32_t slot,
                 const uint16_t *input, Cache cache, uint16_t *index_cache, Selection selected, IndexScratch s,
                 const StepPlan *step, const uint32_t *ntok) const {
  if (!rows || rows > cache.pool_cells || pos > cache.pool_cells - (step ? 1 : rows))
    throw std::invalid_argument("invalid index span");
  const auto prefix = layer_prefix(layer) + "attention.indexer.";
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  const uint32_t cards = weights.trunk1.empty() ? 1 : 2;
  const uint32_t length = pos + (step ? 1 : rows);
  auto kernel = [&](const char *name) { return lib.get(card, "index_bf16", name); };
  list.launch(kernel("index_norm"), {input, trunk.at(prefix + "q_input_norm.weight"),
              trunk.at(prefix + "q_input_norm.bias"), E, s.norm, cache.pages, 0u, slot, pos, cards, card, step,
                                      nullptr, 0u, nullptr},
              rows, 1, 1, 128);
  project(list, *this, prefix + "wq_b.weight", rows, counts, ntok, 512, E, s.norm, s.query);
  store_index(list, layer, rows, counts, pos, slot, input, cache, index_cache, s, step, ntok);
  project(list, *this, prefix + "weights_proj.weight", rows, counts, ntok, 4, E, input, s.weights);
  const uint32_t pages = (length + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  const uint32_t span = ((pages + cards - 1) / cards) * KV_PAGE_CELLS;
  if (!step && rows >= 2 && !lib.arch(card).is_hpg() && (uintptr_t(s.query) & 63u) == 0) {
    list.launch(kernel("index_scores_xmx"),
                {s.query, index_cache, s.weights, cache.pages, cache.npp, slot, rows, length, s.scores, cards, card,
                 cache.host_index, cache.resident},
                (span + 63) / 64, (rows + 15) / 16, 1, 64);
  } else {
    list.launch(kernel("index_scores"),
                {s.query, index_cache, s.weights, cache.pages, cache.npp, slot, length, s.scores, cards, card, step,
                 cache.host_index, cache.resident},
                (span + 63) / 64, rows, 1, 64);
  }
  if (cards == 2) {
    if (length <= budget) return causal(list, pos, rows, selected, step);
    if (!s.candidates) throw std::invalid_argument("missing index candidates");
    list.launch(kernel("index_candidates"), {s.scores, length, pos, budget, card, s.candidates, step}, rows, 1, 1, 1024);
  } else {
    list.launch(kernel("index_select"), {s.scores, length, pos, budget, selected.cells, selected.count, s.best, step},
                rows, 1, 1, 1024);
  }
}

void MQA::merge(ze::List &list, uint32_t rows, uint32_t pos, Selection selected, const void *local,
                const void *remote, float *scores, const StepPlan *step) const {
  list.launch(lib.get(card, "index_bf16", "index_join"),
              {local, remote, card, pos + (step ? 1 : rows), pos, budget, scores, selected.cells, selected.count, step},
              rows, 1, 1, 1024);
}

void MQA::causal(ze::List &list, uint32_t pos, uint32_t rows, Selection selected, const StepPlan *step) const {
  if (!rows || rows > budget || pos > budget - (step ? 1 : rows)) throw std::invalid_argument("MQA needs sparse selection");
  list.launch(lib.get(card, "attention_bf16", "attn_causal"), {pos, selected.cells, selected.count, step}, rows, 1, 1, 128);
}

void MQA::store(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                const StepPlan *step, const uint16_t *input, Cache cache, Scratch s) const {
  const auto prefix = layer_prefix(layer) + "attention.";
  const uint32_t *ntok = prompt ? &prompt->n : nullptr;
  project(list, *this, prefix + "wk.weight", rows, counts, ntok, D, E, input, s.key, layer == draft_layer);
  project(list, *this, prefix + "wv.weight", rows, counts, ntok, D, E, input, s.value, layer == draft_layer);
  list.launch(lib.get(card, "attention_bf16", "attn_store"),
              {s.key, s.value, cache.key, cache.value, cache.pages, cache.npp, prompt, step,
               cache.host_key, cache.host_value, cache.resident, cache.physical}, rows, 1, 1, D);
}

void MQA::record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                 const StepPlan *step, const uint16_t *input, Cache cache, Selection selected, Scratch s,
                 uint16_t *output) const {
  if (!rows || (!!prompt == !!step) || (step && rows > kRows)) throw std::invalid_argument("invalid MQA run");
  const bool dual = !weights.trunk1.empty();
  const uint32_t h = dual ? H / 2 : H, q = h * D;
  if (dual ? !s.out : !output) throw std::invalid_argument("missing MQA output");
  const auto prefix = layer_prefix(layer) + "attention.";
  const uint32_t *ntok = prompt ? &prompt->n : nullptr;
  auto kernel = [&](const char *name) { return lib.get(card, "attention_bf16", name); };
  if (rows <= 8 && !ntok) {
    const auto &trunk = card ? weights.trunk1 : weights.trunk;
    const uint32_t wgs = (q + 15u) / 16u + (D + 15u) / 16u + (D + 15u) / 16u;
    const uint32_t ksplit = layer == draft_layer ? 1u : 8u;
    list.launch(lib.get(card, "common_r8", "mv_xmx_bf16_ks_qkv"),
                {trunk.at(prefix + "wq.weight"), q, trunk.at(prefix + "wk.weight"), D, trunk.at(prefix + "wv.weight"), D,
                 E, input, counts, ksplit, s.query, s.key, s.value},
                wgs, 1, 1, lib.arch(card).vector_sg * ksplit);
    list.launch(kernel("attn_store"),
                {s.key, s.value, cache.key, cache.value, cache.pages, cache.npp, prompt, step,
               cache.host_key, cache.host_value, cache.resident, cache.physical}, rows, 1, 1, D);
  } else {
    project(list, *this, prefix + "wq.weight", rows, counts, ntok, q, E, input, s.query);
    store(list, layer, rows, counts, prompt, step, input, cache, s);
  }
  if (prompt) {
    list.launch(kernel("attn_transpose"), {s.query, s.qt}, h, rows, 1, D);
    const uint32_t group_rows = 8 / (h / 8);
    const uint32_t groups = (rows + group_rows - 1) / group_rows;
    list.launch(kernel("p_attn_xmx"),
                {s.qt, cache.pages, cache.key, cache.value, h, h, 1u, selected.cells, selected.count, prompt,
                 s.context, cache.npp, cache.pool_cells, cache.host_key, cache.host_value, cache.resident},
                1, groups, 1, lib.arch(card).vector_sg * 16u);
  } else {
    list.launch(kernel(dual ? "attn_split8" : "attn_split"),
                {s.query, cache.key, cache.value, cache.pages, cache.npp, h, 1u, selected.cells, selected.count,
                 step, s.part, cache.host_key, cache.host_value, cache.resident}, 1, rows, h, D);
    list.launch(kernel(dual ? "attn_merge8" : "attn_merge"), {h, selected.count, step, s.part, s.context},
                h, rows, 1, D);
  }
  auto *wo = (card ? weights.trunk1 : weights.trunk).at(prefix + "wo.weight");
  project_bf16(list, lib, card, wo, E, q, rows, counts, ntok, s.context, dual ? s.out : nullptr,
               E, dual ? nullptr : output, 0u, dual ? s.peer_out : nullptr);
}

}  // namespace engine::nemochonk
