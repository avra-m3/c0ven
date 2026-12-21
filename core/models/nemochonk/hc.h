// Nano's static connections. All buffers are BF16 except the uint32 token IDs.
#pragma once

#include <stdexcept>

#include "models/nemochonk/residency.h"
#include "ze/library.h"

namespace engine::nemochonk {

struct Connections {
  ze::Library &lib;
  const Residency &weights;
  uint32_t card, width, streams;
  float eps, max_forget;

  const auto &trunk() const { return card ? weights.trunk1 : weights.trunk; }

  void rms(ze::List &list, uint32_t rows, const uint16_t *input, const std::string &name, uint16_t *out) const {
    list.launch(lib.get(card, "router_bf16", "latent_norm"),
                {input, trunk().at(name + ".weight"), width, eps, out}, rows, 1, 1, 256);
  }

  void embed(ze::List &list, uint32_t rows, const uint32_t *ids, uint16_t *residual) const {
    list.launch(lib.get(card, "common_r8", "hc_embed_bf16"),
                {trunk().at("tok_embeddings.weight"), ids, width, streams, residual},
                width * streams / 64, rows, 1, 64);
  }

  void read(ze::List &list, uint32_t rows, const uint16_t *residual, const std::string &reader,
            const std::string &norm, uint16_t *collapsed, uint16_t *normalized) const {
    list.launch(lib.get(card, "common_r8", "hc_read_norm_bf16"),
                {residual, width, streams, trunk().at(reader + ".read_logit"),
                 trunk().at(norm + ".weight"), eps, collapsed, normalized}, rows, 1, 1, 256);
  }

  void write(ze::List &list, uint32_t rows, uint16_t *residual, const std::string &writer, const uint16_t *block) const {
    list.launch(lib.get(card, "common_r8", "hc_write_bf16"),
                {residual, width, streams, trunk().at(writer + ".write_logit"),
                 trunk().at(writer + ".discount.retention_logit"), max_forget, block}, width / 256, rows, 1, 64);
  }

  void write_read(ze::List &list, uint32_t rows, uint16_t *residual, const std::string &writer, const uint16_t *block,
                  const std::string &reader1, const std::string &norm1_name, uint16_t *norm1,
                  const std::string &reader2 = {}, const std::string &norm2_name = {},
                  uint16_t *norm2 = nullptr) const {
    // Each of 256 threads keeps at most four vectors of four values per reader.
    if (width % 4 || width > 4096 || streams > 4)
      throw std::invalid_argument("unsupported Nano fused connection shape");
    if (reader2.empty()) {
      list.launch(lib.get(card, "common_r8", "hc_write_read_norm_1"),
                  {residual, width, streams, trunk().at(writer + ".write_logit"),
                   trunk().at(writer + ".discount.retention_logit"), max_forget, block,
                   trunk().at(reader1 + ".read_logit"), trunk().at(norm1_name + ".weight"), eps, norm1},
                  rows, 1, 1, 256);
      return;
    }
    const void *r2 = trunk().at(reader2 + ".read_logit");
    const void *g2 = trunk().at(norm2_name + ".weight");
    list.launch(lib.get(card, "common_r8", "hc_write_read_norm_bf16"),
                {residual, width, streams, trunk().at(writer + ".write_logit"),
                 trunk().at(writer + ".discount.retention_logit"), max_forget, block,
                 trunk().at(reader1 + ".read_logit"), trunk().at(norm1_name + ".weight"), eps, norm1,
                 r2, g2, norm2},
                rows, 1, 1, 256);
  }
};

}  // namespace engine::nemochonk
