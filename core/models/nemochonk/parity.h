// Optional native trace for the independent trajectory checker.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "models/nemochonk/mixers.h"
#include "models/nemochonk/moe.h"
#include "models/nemochonk/pair.h"

namespace engine::nemochonk {
class Parity {
  std::ofstream routes_, cell_file_, score_file_, states_;
  std::ifstream forced_;
  std::vector<int32_t> ids_;
  std::vector<float> weights_, scores_;
  std::vector<uint32_t> cells_;
  Routes selected_{};

  template <typename T>
  static void write(std::ofstream &stream, const std::vector<T> &v) {
    stream.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
  }

 public:
  Parity(const std::filesystem::path &dir, std::string_view mode) {
    if (mode != "forced" && mode != "live") throw std::invalid_argument("expected forced or live parity");
    if (mode == "forced") {
      auto *path = std::getenv("NANO_FORCE_ROUTES");
      if (!path) throw std::invalid_argument("missing forced routes");
      forced_.exceptions(std::ios::badbit | std::ios::failbit);
      forced_.open(path, std::ios::binary);
    }
    auto open = [&](std::ofstream &stream, const char *file) {
      stream.exceptions(std::ios::badbit | std::ios::failbit);
      stream.open(dir / file, std::ios::binary);
    };
    open(routes_, "routes.bin");
    open(cell_file_, "cells.bin");
    open(score_file_, "scores.bin");
    open(states_, "states.bin");
  }

  const Routes *force(uint32_t n) {
    if (!forced_.is_open()) return nullptr;
    ids_.resize(n * Router::used);
    weights_.resize(ids_.size());
    forced_.read(reinterpret_cast<char *>(ids_.data()), ids_.size() * sizeof(int32_t));
    forced_.read(reinterpret_cast<char *>(weights_.data()), weights_.size() * sizeof(float));
    selected_ = {ids_.data(), weights_.data()};
    return &selected_;
  }

  void routes(ze::List &list, const Moe &moe, uint32_t n, ze::List *peer, Pair *chain = nullptr) {
    if (chain) {
      const auto ranks = n * Router::used;
      std::vector<int32_t> ids(2 * ranks);
      std::vector<float> weights(ids.size());
      for (unsigned c = 0; c < 2; ++c) {
        const auto s = moe.selected(c);
        chain->list(c).copy(ids.data() + c * ranks, s.ids, ranks * sizeof(int32_t));
        chain->list(c).copy(weights.data() + c * ranks, s.weights, ranks * sizeof(float));
      }
      chain->after([this, ranks, ids = std::move(ids), weights = std::move(weights)]() mutable {
        if (!std::equal(ids.begin(), ids.begin() + ranks, ids.begin() + ranks) ||
            std::memcmp(weights.data(), weights.data() + ranks, ranks * sizeof(float)))
          throw std::runtime_error("Nano route replicas differ");
        ids.resize(ranks);
        weights.resize(ranks);
        write(routes_, ids);
        write(routes_, weights);
      });
      return;
    }
    const auto s = moe.selected();
    ids_.resize(n * Router::used);
    weights_.resize(ids_.size());
    list.copy(ids_.data(), s.ids, ids_.size() * sizeof(int32_t));
    list.copy(weights_.data(), s.weights, weights_.size() * sizeof(float));
    list.synchronize();
    if (peer) {
      const auto other = moe.selected(1);
      std::vector<int32_t> ids(ids_.size());
      std::vector<float> weights(weights_.size());
      peer->copy(ids.data(), other.ids, ids.size() * sizeof(int32_t));
      peer->copy(weights.data(), other.weights, weights.size() * sizeof(float));
      peer->synchronize();
      if (ids != ids_ || std::memcmp(weights.data(), weights_.data(), weights.size() * sizeof(float)))
        throw std::runtime_error("Nano route replicas differ");
    }
    write(routes_, ids_);
    write(routes_, weights_);
  }

  void capture(Mixers &mixers, uint32_t pos, uint32_t n, const StepPlan *batch) {
    cells_.assign(size_t(n) * 2048, UINT32_MAX);
    auto length = pos + (batch ? 1 : n);
    if (batch)
      for (uint32_t i = 0; i < n; ++i) length = std::max(length, batch->rows[i].pos + 1);
    scores_.assign(length > 2048 ? size_t(n) * length : 0, 0);
    mixers.capture_cells(cells_.data(), scores_.empty() ? nullptr : scores_.data());
  }

  void cells(uint32_t pos, uint32_t n, Pair *chain, const StepPlan *batch) {
    std::vector<uint32_t> counts(n);
    for (uint32_t i = 0; i < n; ++i) counts[i] = std::min(2048u, (batch ? batch->rows[i].pos : pos + i) + 1);
    if (chain) {
      chain->after([this, counts = std::move(counts), cells = std::move(cells_), scores = std::move(scores_)] {
        write(cell_file_, counts);
        write(cell_file_, cells);
        if (!scores.empty()) write(score_file_, scores);
      });
      return;
    }
    write(cell_file_, counts);
    write(cell_file_, cells_);
    if (!scores_.empty()) write(score_file_, scores_);
  }

  void states(Mixers &mixers, uint32_t slot) {
    // The checkpoint interleaves history and [head,value,key] matrices.
    constexpr size_t history = 3 * GDP::C * sizeof(uint16_t);
    constexpr size_t stride = history + GDP::state_size * sizeof(float);
    std::vector<uint8_t> checkpoint(mixers.checkpoint_bytes());
    if (checkpoint.size() != 32 * stride) throw std::runtime_error("unexpected GDP checkpoint size");
    mixers.save(slot, checkpoint.data());
    std::vector<float> state(GDP::state_size);
    for (size_t off = history; off < checkpoint.size(); off += stride) {
      for (uint32_t h = 0; h < GDP::heads; ++h)
        for (uint32_t v = 0; v < GDP::value; ++v)
          for (uint32_t k = 0; k < GDP::key; ++k) {
            const auto j = (h * GDP::value + v) * GDP::key + k;
            std::memcpy(&state[(h * GDP::key + k) * GDP::value + v], checkpoint.data() + off + 4 * j, 4);
          }
      write(states_, state);
    }
  }
};
}  // namespace engine::nemochonk
