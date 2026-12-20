#include "models/nemochonk/gdp.h"

#include <stdexcept>

namespace engine::nemochonk {

void GDP::record(ze::List &list, uint32_t layer, uint32_t rows, const uint32_t *counts, const PromptPlan *prompt,
                 const uint16_t *input, Cache cache, Scratch s, uint16_t *output) const {
  if (!rows || (!prompt && rows != 1 && !cache.step)) throw std::invalid_argument("missing GDP decode plan");
  const auto prefix = "layers." + std::to_string(layer) + ".attention.";
  const uint32_t h = weights.trunk1.empty() ? heads : heads / 2;
  const uint32_t q = h * key, v = h * value, c = q + updates * (q + v);
  auto weight = [&](const char *name) { return (card ? weights.trunk1 : weights.trunk).at(prefix + name); };
  auto kernel = [&](const char *name) { return lib.get(card, "gdn_bf16", name); };
  auto mv = [&](const char *name, uint32_t n, uint32_t k, const uint16_t *x, float *y, uint32_t stride,
                uint16_t *yb = nullptr) {
    for (uint32_t r = 0; r < rows; r += 8) {
      auto *dest = yb ? yb + r * n : nullptr;
      list.launch(lib.get(card, "common_r8", "mv_xmx_bf16"),
                  {weight(name), n, k, k, x + r * k, counts + r / 8, y + r * stride, stride, 0u, 1.f, n, 4u, dest},
                  (n + 15) / 16, 1, 1, 64);
    }
  };
  mv("wq.weight", q, E, input, s.m, c);
  mv("wk.weight", q * updates, E, input, s.m + q, c);
  mv("wv.weight", v * updates, E, input, s.m + q * (1 + updates), c);
  mv("wo_gate.weight", v, E, input, s.z, v);
  mv("w_decay.weight", h, E, input, s.a, h);
  mv("w_beta.weight", h * updates, E, input, s.b, h * updates);
  list.launch(kernel("gdn_project"), {s.m, s.projected}, c / 128, rows, 1, 128);
  list.launch(kernel("gdn_conv_bf16"),
              {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
               cache.history, s.u, q, cache.step, cache.slot_bytes}, c / key, rows, 1, key);
  list.launch(kernel("gdn_save_bf16"), {s.projected, rows, cache.history, cache.step, cache.slot_bytes, cache.window_history},
              c / 128, prompt ? 1 : rows, 1, 128);
  list.launch(kernel("gdn_gates_bf16"), {s.a, s.b, weight("decay.A_log"), weight("decay.dt_bias"), s.gb, h},
              1, rows, 1, 32);
  if (prompt) {
    list.launch(kernel("p_gdn_recur"), {s.u, c, s.gb, cache.state, uint64_t(v * key), h, h, prompt, s.raw},
                v / 16, 1, 1, 64);
  } else {
    list.launch(kernel("gdn_decode"), {s.u, s.gb, cache.state, s.raw, cache.step, cache.slot_bytes, cache.window_state},
                h, rows, 1, value * 4);
  }
  auto *norm = weight("o_norm.weight") + card * v * sizeof(uint16_t);
  list.launch(kernel("gdn_gated_bf16"), {s.raw, s.z, norm, s.gated}, h, rows, 1, value);
  mv("wo.weight", E, v, s.gated, s.out, E, h == heads ? output : nullptr);
}

}  // namespace engine::nemochonk
