// Replay each MQA mixer with HF-seeded pages and independently with GPU-carried pages.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/mqa.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  if (argc != 4) throw std::invalid_argument("expected model, fixture and output directories");
  SafetensorsSource source(argv[1]);
  const auto weights = load_weights(source);
  const auto pattern = source.params.at("hybrid_layer_pattern").get<std::string>();
  std::vector<LayerPlan> plan;
  for (uint32_t i = 0; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  std::ifstream in(std::filesystem::path(argv[2]) / "input.bin", std::ios::binary);
  std::ofstream out(std::filesystem::path(argv[3]) / "output.bin", std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  MQA mqa{lib, trunk, 0};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t capacity = 32, E = MQA::E, D = MQA::D, Q = MQA::Q, budget = MQA::budget;
  constexpr uint32_t npp = 9, pool = npp * KV_PAGE_CELLS;
  std::vector<void *> allocations;
  auto alloc = [&](size_t bytes, bool host = false) {
    allocations.push_back(host ? rt.alloc_host(bytes) : rt.alloc_device(0, bytes));
    return allocations.back();
  };
  auto bf16 = [&](size_t n) { return static_cast<uint16_t *>(alloc(n * 2)); };
  auto f32 = [&](size_t n) { return static_cast<float *>(alloc(n * 4)); };
  MQA::Scratch scratch{f32(8 * Q), f32(MQA::parts), bf16(capacity * Q), bf16(capacity * D),
                       bf16(capacity * D), bf16(capacity * Q), bf16(capacity * Q)};
  MQA::Selection selected{static_cast<uint32_t *>(alloc(capacity * budget * 4)),
                          static_cast<uint32_t *>(alloc(capacity * 4))};
  auto *input = bf16(capacity * E), *output = bf16(capacity * E);
  auto *pp = static_cast<PromptPlan *>(alloc(sizeof(PromptPlan), true));
  auto *sp = static_cast<StepPlan *>(alloc(sizeof(StepPlan), true));
  auto *counts = static_cast<uint32_t *>(alloc(capacity / 8 * 4, true));
  auto *pages = static_cast<uint32_t *>(alloc(npp * 4, true));
  // Reverse the pages so reading or writing logical positions as physical offsets fails.
  for (uint32_t p = 0; p < npp; p++) pages[p] = npp - 1 - p;
  *pp = {27, 0, 0, 0};
  *sp = {};
  sp->nrows = 1;
  MQA::Cache caches[2];
  for (auto &cache : caches) cache = {bf16(pool * D), bf16(pool * D), pages, npp, pool};
  std::vector<char> stage(capacity * Q * 2);
  auto upload = [&](void *dst, size_t n) {
    in.read(stage.data(), n);
    list.copy(dst, stage.data(), n);
    list.synchronize();
  };
  auto save = [&](const void *src, size_t n) {
    list.copy(stage.data(), src, n);
    list.synchronize();
    out.write(stage.data(), n);
  };
  auto transfer = [&](MQA::Cache cache, uint32_t length, bool seed) {
    for (auto *base : {cache.key, cache.value})
      for (uint32_t pos = 0; pos < length; pos += KV_PAGE_CELLS) {
        auto *p = base + pages[pos / KV_PAGE_CELLS] * KV_PAGE_CELLS * D;
        auto bytes = std::min(uint32_t(KV_PAGE_CELLS), length - pos) * D * 2;
        if (seed) upload(p, bytes);
        else save(p, bytes);
      }
  };
  uint32_t layers = 0, poison = 0x7fc07fc0;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '*') continue;
    ++layers;
    for (uint32_t step = 0; step < 8; ++step) {
      const uint32_t rows = step ? 1 : pp->n, length = pp->n + step, pos = length - rows;
      sp->rows[0].pos = pos;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      upload(input, rows * E * 2);
      for (auto &cache : caches) {
        if (!step || &cache == caches) {
          for (auto *p : {cache.key, cache.value}) list.fill(p, &poison, 4, pool * D * 2);
          if (step) transfer(cache, pos, true);
        }
        list.fill(selected.cells, &poison, 4, rows * budget * 4);
        list.fill(selected.count, &poison, 4, rows * 4);
        list.fill(scratch.context, &poison, 4, rows * Q * 2);
        mqa.causal(list, pos, rows, selected);
        mqa.record(list, i, rows, counts, step ? nullptr : pp, step ? sp : nullptr, input, cache, selected, scratch, output);
        save(output, rows * E * 2);
        transfer(cache, length, false);
        save(scratch.query, rows * Q * 2);
        save(scratch.context, rows * Q * 2);
        save(selected.count, rows * 4);
        save(selected.cells, rows * budget * 4);
      }
    }
    std::cout << "MQA layer=" << i << " prompt=27 decode=7 isolated+chained\n";
  }
  if (layers != 8 || in.peek() != EOF) throw std::runtime_error("unexpected MQA coverage");
  out.close();
  for (auto p : allocations) rt.free(p);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
