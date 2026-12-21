#include "models/nemochonk/router.h"
#include "models/nemochonk/gemm.h"

namespace engine::nemochonk {
namespace {

void project(ze::List &list, const Connections &hc, Router::Batch batch, const std::string &name, uint32_t n,
             uint32_t k, const uint16_t *x, float *logits, uint16_t *y) {
  auto *w = hc.trunk().at(name);
  project_bf16(list, hc.lib, hc.card, w, n, k, batch.rows, batch.counts, batch.ntok, x,
               logits, n, y, batch.projection);
}
}  // namespace

void Router::gate(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, Selection s) const {
  project(list, hc, batch, layer_prefix(layer) + "gate.weight", experts, E, norm, s.logits, nullptr);
  auto *bias = hc.trunk().at(layer_prefix(layer) + "router_biases");
  list.launch(hc.lib.get(hc.card, "router_bf16", "route_sigmoid"),
              {s.logits, bias, scale, s.ids, s.weights}, batch.rows, 1, 1, 16);
}

void Router::begin(ze::List &list, uint32_t layer, Batch batch, const uint16_t *pre_mixer, uint16_t *read,
                   uint16_t *norm, uint16_t *down, Selection selected) const {
  const auto p = layer_prefix(layer);
  hc.read(list, batch.rows, pre_mixer, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm", read, norm);
  gate(list, layer, batch, norm, selected);
  project_input(list, layer, batch, norm, down);
}

void Router::project_input(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, uint16_t *down) const {
  project(list, hc, batch, layer_prefix(layer) + "routed_expert_down_proj.weight", latent, E, norm, nullptr, down);
}

void Router::finish(ze::List &list, uint32_t layer, Batch batch, const uint16_t *sum, uint16_t *norm,
                    uint16_t *up) const {
  const auto p = layer_prefix(layer);
  auto *gamma = hc.trunk().at(p + "routed_expert_norm.weight");
  list.launch(hc.lib.get(hc.card, "router_bf16", "latent_norm"),
              {sum, gamma, latent, hc.eps, norm}, batch.rows, 1, 1, 256);
  project(list, hc, batch, p + "routed_expert_up_proj.weight", E, latent, norm, nullptr, up);
}

void Router::project_output(ze::List &list, uint32_t layer, Batch batch, const uint16_t *norm, uint16_t *up) const {
  project(list, hc, batch, layer_prefix(layer) + "routed_expert_up_proj.weight", E, latent, norm, nullptr, up);
}

}  // namespace engine::nemochonk
