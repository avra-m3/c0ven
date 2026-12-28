#include "models/nemochonk/mqa.h"
#include "models/nemochonk/gemm.h"
#include "models/nemochonk/rows.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace engine::nemochonk {

namespace {
// A draft cell written by a short commit can fall inside a full GEMM tile on replay.
// Accumulate its key, value and index in GEMM order, with no split across K.
void project(ze::List &list, const MQA &m, const std::string &name, uint32_t rows, const uint32_t *counts,
             const uint32_t *ntok, uint32_t n, uint32_t k, const uint16_t *x, uint16_t *dest, float *scratch,
             bool draft_cell = false) {
  project_weight(list, m.lib, m.weights, m.card, name, n, k, rows, counts, ntok, x,
                 dest ? nullptr : scratch, n, dest, 0u, nullptr, draft_cell);
}
}  // namespace

bool MQA::default_fp32_prompt() {
  const char *mode = std::getenv("NANO_ATTN_FP32");
  return mode && std::string_view(mode) == "1";
}

void MQA::store_index(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos,
                      uint32_t slot, const uint16_t *input, Cache cache, uint8_t *index_cache, IndexScratch s,
                      float *projection, const StepPlan *step, const uint32_t *ntok) const {
  const auto prefix = layer_prefix(layer) + "attention.indexer.";
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  const uint32_t cards = weights.trunk1.empty() ? 1 : 2;
  project(list, *this, prefix + "wk.weight", rows, counts, ntok, 128, E, input, s.key, projection, layer == draft_layer);
  if (cache.format.fp8_index) {
    list.launch(lib.get(card, "index_bf16", "index_norm_fp8"),
                {s.key, trunk.at(prefix + "k_norm.weight"), trunk.at(prefix + "k_norm.bias"),
                 index_cache, cache.pages, cache.npp, slot, pos, cards, card, step}, rows, 1, 1, 128);
  } else {
    list.launch(lib.get(card, "index_bf16", "index_norm"),
                {s.key, trunk.at(prefix + "k_norm.weight"), trunk.at(prefix + "k_norm.bias"),
                 128u, index_cache, cache.pages, cache.npp, slot, pos, cards, card, step}, rows, 1, 1, 128);
  }
}

void MQA::select(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, uint32_t pos, uint32_t slot,
                 const uint16_t *input, Cache cache, uint8_t *index_cache, Selection selected, IndexScratch s,
                 float *projection, const StepPlan *step, const uint32_t *ntok) const {
  if (!rows || rows > cache.pool_cells || pos > cache.pool_cells - (step ? 1 : rows))
    throw std::invalid_argument("invalid index span");
  const auto prefix = layer_prefix(layer) + "attention.indexer.";
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  const uint32_t cards = weights.trunk1.empty() ? 1 : 2;
  const uint32_t length = pos + (step ? 1 : rows);
  auto kernel = [&](const char *name) { return lib.get(card, "index_bf16", name); };
  list.launch(kernel("index_norm"), {input, trunk.at(prefix + "q_input_norm.weight"),
              trunk.at(prefix + "q_input_norm.bias"), E, s.norm, cache.pages, 0u, slot, pos, cards, card, step},
              rows, 1, 1, 128);
  project(list, *this, prefix + "wq_b.weight", rows, counts, ntok, 512, E, s.norm, s.query, projection);
  store_index(list, layer, rows, counts, pos, slot, input, cache, index_cache, s, projection, step, ntok);
  project(list, *this, prefix + "weights_proj.weight", rows, counts, ntok, 4, E, input, s.weights, projection);
  const uint32_t pages = (length + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  const uint32_t span = ((pages + cards - 1) / cards) * KV_PAGE_CELLS;
  if (!step && rows >= 2 && (uintptr_t(s.query) & 63u) == 0) {
    list.launch(kernel(cache.format.fp8_index ? "index_scores_xmx_fp8" : "index_scores_xmx"),
                {s.query, index_cache, s.weights, cache.pages, cache.npp, slot, rows, length, s.scores, cards, card},
                (span + 63) / 64, (rows + 15) / 16, 1, 64);
  } else {
    list.launch(kernel(cache.format.fp8_index ? "index_scores_fp8" : "index_scores"),
                {s.query, index_cache, s.weights, cache.pages, cache.npp, slot, length, s.scores, cards, card, step},
                (span + 63) / 64, rows, 1, 64);
  }
  if (cards == 2) {
    if (length <= budget) return causal(list, pos, rows, selected, step);
    if (!s.candidates) throw std::invalid_argument("missing index candidates");
    list.launch(kernel("index_candidates"), {s.scores, length, pos, budget, card, s.candidates, step}, rows, 1, 1, 1024);
  } else {
    list.launch(kernel("index_select"), {s.scores, length, pos, budget, selected.cells, selected.count, s.best},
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

void MQA::record_prompt(ze::List &list, uint32_t rows, const PromptPlan *prompt, Cache cache,
                        Selection selected, Scratch s) const {
  const uint32_t h = weights.trunk1.empty() ? H : H / 2;
  if (fp32_prompt && !s.prompt_context) throw std::invalid_argument("missing FP32 prompt context");
  if (cache.format.fp8_kv) {
    list.launch(lib.get(card, "attention_bf16", "p_attn_fp8"),
                {s.query, cache.pages, cache.key, cache.value, h, 1u, selected.cells, selected.count, prompt,
                 fp32_prompt ? nullptr : s.context, fp32_prompt ? s.prompt_context : nullptr, cache.npp},
                fp32_prompt ? h : h / 8, rows, 1, D);
    return;
  }
  const uint32_t group_rows = (fp32_prompt ? 16u : 8u) / (h / 8);
  const uint32_t groups = (rows + group_rows - 1) / group_rows;
  if (fp32_prompt) {
    list.launch(lib.get(card, "attention_bf16", "p_attn_fp32"),
                {s.qt, cache.pages, cache.key, cache.value, h, h, 1u, selected.cells, selected.count, prompt,
                 s.prompt_context, cache.npp}, 1, groups, 1, lib.arch(card).vector_sg * 16u);
  } else {
    list.launch(lib.get(card, "attention_bf16", "p_attn_xmx"),
                {s.qt, cache.pages, cache.key, cache.value, h, h, 1u, selected.cells, selected.count, prompt,
                 s.context, cache.npp, cache.pool_cells}, 1, groups, 1, lib.arch(card).vector_sg * 16u);
  }
}

void MQA::store(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                const StepPlan *step, const uint16_t *input, Cache cache, Scratch s) const {
  const auto prefix = layer_prefix(layer) + "attention.";
  const uint32_t *ntok = prompt ? &prompt->n : nullptr;
  project(list, *this, prefix + "wk.weight", rows, counts, ntok, D, E, input, s.key, s.projection, layer == draft_layer);
  project(list, *this, prefix + "wv.weight", rows, counts, ntok, D, E, input, s.value, s.projection, layer == draft_layer);
  list.launch(lib.get(card, "attention_bf16", cache.format.fp8_kv ? "attn_store_fp8" : "attn_store"),
              {s.key, s.value, cache.key, cache.value, cache.pages, cache.npp, prompt, step}, rows, 1, 1, D);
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
  if (rows <= 8 && !ntok && !weights.is_mxfp8(prefix + "wq.weight") &&
      !weights.is_mxfp8(prefix + "wk.weight") && !weights.is_mxfp8(prefix + "wv.weight")) {
    const auto &trunk = card ? weights.trunk1 : weights.trunk;
    const uint32_t wgs = (q + 15u) / 16u + (D + 15u) / 16u + (D + 15u) / 16u;
    const uint32_t ksplit = layer == draft_layer ? 1u : 8u;
    list.launch(lib.get(card, "common_r8", "mv_xmx_bf16_ks_qkv"),
                {trunk.at(prefix + "wq.weight"), q, trunk.at(prefix + "wk.weight"), D, trunk.at(prefix + "wv.weight"), D,
                 E, input, counts, ksplit, s.query, s.key, s.value},
                wgs, 1, 1, lib.arch(card).vector_sg * ksplit);
    list.launch(kernel(cache.format.fp8_kv ? "attn_store_fp8" : "attn_store"),
                {s.key, s.value, cache.key, cache.value, cache.pages, cache.npp, prompt, step}, rows, 1, 1, D);
  } else {
    project(list, *this, prefix + "wq.weight", rows, counts, ntok, q, E, input, s.query, s.projection);
    store(list, layer, rows, counts, prompt, step, input, cache, s);
  }
  if (prompt) {
    if (!cache.format.fp8_kv) list.launch(kernel("attn_transpose"), {s.query, s.qt}, h, rows, 1, D);
    record_prompt(list, rows, prompt, cache, selected, s);
  } else {
    const char *split_name = cache.format.fp8_kv ? (dual ? "attn_split8_fp8" : "attn_split_fp8")
                                                 : (dual ? "attn_split8" : "attn_split");
    list.launch(kernel(split_name),
                {s.query, cache.key, cache.value, cache.pages, cache.npp, h, 1u, selected.cells, selected.count,
                 step, s.part}, 1, rows, h, D);
    list.launch(kernel(dual ? "attn_merge8" : "attn_merge"), {h, selected.count, step, s.part, s.context},
                h, rows, 1, D);
  }
  if (prompt && fp32_prompt) {
    // Keep PV in FP32 through Wo to avoid rounding the context and the mixer separately.
    for (uint32_t r = 0; r < rows; r += 8) {
      uint32_t n = std::min(8u, rows - r);
      project_f32(list, lib, weights, card, prefix + "wo.weight", E, q, n, s.prompt_context + r * q,
                  dual ? s.out + r * E : s.projection);
      if (dual) continue;
      list.launch(lib.get(card, "common_r8", "to_bf16_rows"),
                  {s.projection, E, E, counts + r / 8, output + r * E}, E / 64, n, 1, 64);
    }
  } else if (dual && s.peer_out && (!prompt || !fp32_prompt)) {
    project_weight(list, lib, weights, card, prefix + "wo.weight", E, q, rows, counts, ntok, s.context,
                   s.out, E, nullptr, 0u, s.peer_out);
  } else {
    project(list, *this, prefix + "wo.weight", rows, counts, ntok, E, q, s.context, dual ? nullptr : output,
            dual ? s.out : s.projection);
  }
}

}  // namespace engine::nemochonk
