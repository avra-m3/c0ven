#include "models/nemochonk/gdp.h"

#include <stdexcept>

namespace engine::nemochonk {

void GDP::record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                 const uint16_t *input, Cache cache, Scratch s, uint16_t *output) const {
  if (!rows || (!prompt && rows != 1)) throw std::invalid_argument("expected one decode row or a GDP prompt");
  const auto prefix = "layers." + std::to_string(layer) + ".attention.";
  auto weight = [&](const char *name) { return weights.trunk.at(prefix + name); };
  auto kernel = [&](const char *name) { return lib.get(card, "gdn_bf16", name); };
  auto mv = [&](const char *name, uint32_t n, uint32_t k, const uint16_t *x, float *y, uint32_t stride,
                uint16_t *yb = nullptr) {
    for (uint32_t r = 0; r < rows; r += 8) {
      auto *dest = yb ? yb + r * n : nullptr;
      list.launch(lib.get(card, "common", "mv_xmx_bf16"),
                  {weight(name), n, k, k, x + r * k, counts + r / 8, y + r * stride, stride, 0u, 1.f, n, 4u, dest},
                  (n + 15) / 16, 1, 1, 64);
    }
  };
  mv("wq.weight", Q, E, input, s.m, C);
  mv("wk.weight", Q * updates, E, input, s.m + Q, C);
  mv("wv.weight", V * updates, E, input, s.m + Q * (1 + updates), C);
  mv("wo_gate.weight", V, E, input, s.z, V);
  mv("w_decay.weight", heads, E, input, s.a, heads);
  mv("w_beta.weight", heads * updates, E, input, s.b, heads * updates);
  list.launch(kernel("gdn_project"), {s.m, s.projected}, C / 128, rows, 1, 128);
  list.launch(kernel("gdn_conv_bf16"),
              {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
               cache.history, s.u}, C / key, rows, 1, key);
  list.launch(kernel("gdn_save_bf16"), {s.projected, rows, cache.history}, C / 128, 1, 1, 128);
  list.launch(kernel("gdn_gates_bf16"), {s.a, s.b, weight("decay.A_log"), weight("decay.dt_bias"), s.gb},
              1, rows, 1, 32);
  if (prompt) {
    list.launch(kernel("p_gdn_recur"), {s.u, C, s.gb, cache.state, uint64_t(state_size), heads, heads, prompt, s.raw},
                V / 16, 1, 1, 64);
  } else {
    list.launch(kernel("gdn_decode"), {s.u, s.gb, cache.state, s.raw}, heads, 1, 1, value * 4);
  }
  list.launch(kernel("gdn_gated_bf16"), {s.raw, s.z, weight("o_norm.weight"), s.gated}, heads, rows, 1, value);
  mv("wo.weight", E, V, s.gated, s.out, E, output);
}

}  // namespace engine::nemochonk
