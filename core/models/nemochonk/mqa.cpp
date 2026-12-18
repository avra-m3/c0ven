#include "models/nemochonk/mqa.h"

#include <stdexcept>

namespace engine::nemochonk {

void MQA::causal(ze::List &list, uint32_t pos, uint32_t rows, Selection selected) const {
  if (!rows || rows > budget || pos > budget - rows) throw std::invalid_argument("MQA needs sparse selection");
  list.launch(lib.get(card, "attention_bf16", "attn_causal"), {pos, selected.cells, selected.count}, rows, 1, 1, 128);
}

void MQA::record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                 const StepPlan *step, const uint16_t *input, Cache cache, Selection selected, Scratch s,
                 uint16_t *output) const {
  if (!rows || (!!prompt == !!step) || (step && rows != 1)) throw std::invalid_argument("invalid MQA run");
  const auto prefix = "layers." + std::to_string(layer) + ".attention.";
  auto kernel = [&](const char *name) { return lib.get(card, "attention_bf16", name); };
  auto project = [&](const char *name, uint32_t n, uint32_t k, const uint16_t *x, uint16_t *dest) {
    auto *w = weights.trunk.at(prefix + name);
    for (uint32_t r = 0; r < rows; r += 8)
      list.launch(lib.get(card, "common", "mv_xmx_bf16"),
                  {w, n, k, k, x + r * k, counts + r / 8, s.projection, n, 0u, 1.f, n, 4u, dest + r * n},
                  n / 16, 1, 1, 64);
  };
  project("wq.weight", Q, E, input, s.query);
  project("wk.weight", D, E, input, s.key);
  project("wv.weight", D, E, input, s.value);
  list.launch(kernel("attn_store"), {s.key, s.value, cache.key, cache.value, cache.pages, cache.npp, prompt, step},
              rows, 1, 1, D);
  if (prompt) {
    list.launch(kernel("attn_transpose"), {s.query, s.qt}, H, rows, 1, D);
    list.launch(kernel("p_attn_xmx"),
                {s.qt, cache.pages, cache.key, cache.value, H, H, 1u, selected.cells, selected.count, prompt,
                 s.context, cache.npp, cache.pool_cells}, 1, (rows + 7) / 8, 1, 256);
  } else {
    list.launch(kernel("attn_split"),
                {s.query, cache.key, cache.value, cache.pages, cache.npp, H, 1u, selected.cells, selected.count,
                 step, s.part}, 1, 1, budget / 64, D);
    list.launch(kernel("attn_merge"), {H, selected.count, step, s.part, s.context}, H, 1, 1, D);
  }
  project("wo.weight", E, Q, s.context, output);
}

}  // namespace engine::nemochonk
