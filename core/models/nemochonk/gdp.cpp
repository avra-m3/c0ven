#include "models/nemochonk/gdp.h"
#include "models/nemochonk/gemm.h"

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
  const uint32_t *ntok = prompt ? &prompt->n : nullptr;
  auto mv = [&](const char *name, uint32_t n, uint32_t k, const uint16_t *x, float *y, uint32_t stride,
                uint16_t *yb = nullptr) {
    project_bf16(list, lib, card, weight(name), n, k, rows, counts, ntok, x,
                 yb ? nullptr : y, stride, yb, y);
  };
  if (rows <= 8 && !ntok) {
    const uint32_t nq = q, nk = q * updates, nv = v * updates, nz = v, na = h, nb = h * updates;
    const uint32_t wgs = (nq + 15u) / 16u + (nk + 15u) / 16u + (nv + 15u) / 16u +
                         (nz + 15u) / 16u + (na + 15u) / 16u + (nb + 15u) / 16u;
    list.launch(lib.get(card, "common_r8", "mv_xmx_bf16_ks_gdp6"),
                {weight("wq.weight"), nq, weight("wk.weight"), nk, weight("wv.weight"), nv,
                 weight("wo_gate.weight"), nz, weight("w_decay.weight"), na, weight("w_beta.weight"), nb,
                 E, input, counts, 8u, s.projected, c, s.z, s.a, s.b},
                wgs, 1, 1, 128);
  } else {
    mv("wq.weight", q, E, input, s.m, c, s.projected);
    mv("wk.weight", q * updates, E, input, s.m + q, c, s.projected + q);
    mv("wv.weight", v * updates, E, input, s.m + q * (1 + updates), c, s.projected + q * (1 + updates));
    mv("wo_gate.weight", v, E, input, s.z, v);
    mv("w_decay.weight", h, E, input, s.a, h);
    mv("w_beta.weight", h * updates, E, input, s.b, h * updates);
  }
  const bool use_wy = prompt && rows >= 32 && s.wy_u16 && s.wy_max_chunks &&
                      kernel_layout::select_gdn_prompt(lib.arch(card), lib.has_module(card, "gdp_chunk")) ==
                          kernel_layout::GdnPromptMode::chunked_wy;
  auto *norm = weight("o_norm.weight") + card * v * sizeof(uint16_t);
  const bool fused_decode = !prompt;
  if (fused_decode) {
    list.launch(kernel("gdn_conv_save_bf16"),
                {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
                 cache.history, s.u, q, cache.step, cache.slot_bytes, cache.window_history},
                c / key, rows, 1, key);
    list.launch(kernel("gdn_decode_fused"),
                {s.u, s.a, s.b, weight("decay.A_log"), weight("decay.dt_bias"), cache.state, s.z, norm, s.gated,
                 cache.step, cache.slot_bytes, cache.window_state},
                h, rows, 1, value * 4);
  } else if (use_wy) {
    list.launch(kernel("gdn_gates_bf16"), {s.a, s.b, weight("decay.A_log"), weight("decay.dt_bias"), s.gb, h},
                1, rows, 1, 32);
    auto wy = [&](const char *name) { return lib.get(card, "gdp_chunk", name); };
    list.launch(wy("p_gdp_conv_pack_wy"),
                {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
                 cache.history, s.gb, h, rows, s.wy_u16, s.wy_gb},
                c / key, (rows + 63) / 64, 1, 64);
    list.launch(kernel("gdn_save_bf16"), {s.projected, rows, cache.history, cache.step, cache.slot_bytes, cache.window_history},
                c / 128, 1, 1, 128);
    const uint32_t total_steps = rows * updates;
    const uint32_t chunks = (total_steps + 63) / 64;
    const uint32_t wy_nch = h * (2 * key + value);
    list.launch(wy("p_gdp_wy_prep"),
                {s.wy_u16, wy_nch, s.wy_gb, h, total_steps, s.wy_w16, s.wy_u, uint64_t(total_steps),
                 s.wy_kt16, s.wy_gam, s.wy_max_chunks},
                h, chunks, 1, 128);
    list.launch(wy("p_gdp_state_recur"),
                {s.wy_u16, wy_nch, s.wy_w16, s.wy_u, uint64_t(total_steps), cache.state, h, total_steps,
                 s.wy_raw16, s.wy_kt16, s.wy_gam, s.wy_max_chunks},
                h, value / 32, 1, 64);
    list.launch(wy("p_gdp_intra_raw"),
                {s.wy_u16, wy_nch, s.wy_gb, s.wy_u, uint64_t(total_steps), h, total_steps, s.wy_raw16, s.raw},
                h, chunks, 1, 64);
  } else {
    if (prompt && rows > 8) {
      list.launch(kernel("p_gdn_conv_bf16"),
                  {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
                   cache.history, s.u, q, rows},
                  c / key, (rows + 63) / 64, 1, key);
    } else {
      list.launch(kernel("gdn_conv_bf16"),
                  {s.projected, weight("q_conv1d.weight"), weight("k_conv1d.weight"), weight("v_conv1d.weight"),
                   cache.history, s.u, q, cache.step, cache.slot_bytes}, c / key, rows, 1, key);
    }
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
  }
  if (!fused_decode)
    list.launch(kernel("gdn_gated_bf16"), {s.raw, s.z, norm, s.gated}, h, rows, 1, value);
  if (h != heads && s.peer_out) {
    project_bf16(list, lib, card, weight("wo.weight"), E, v, rows, counts, ntok, s.gated,
                 s.out, E, nullptr, s.out, 0u, s.peer_out);
  } else {
    mv("wo.weight", E, v, s.gated, s.out, E, h == heads ? output : nullptr);
  }
}

}  // namespace engine::nemochonk
