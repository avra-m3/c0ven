// Replay each MQA mixer with HF-seeded pages and independently with GPU-carried pages.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "load/safetensors.h"
#include "models/nemochonk/mqa.h"

using namespace engine;
using namespace engine::nemochonk;

int main(int argc, char **argv) try {
  const bool sparse = argc == 5 && std::string_view(argv[4]) == "sparse";
  if (argc != 4 && !sparse) throw std::invalid_argument("expected model, fixture and output directories [sparse]");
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
  std::ofstream attention;
  if (sparse) {
    attention.exceptions(std::ios::badbit | std::ios::failbit);
    attention.open(std::filesystem::path(argv[3]) / "attention.bin", std::ios::binary);
  }
  uint32_t prompt = 27, steps = 8;
  if (sparse) {
    in.read(reinterpret_cast<char *>(&prompt), sizeof(prompt));
    in.read(reinterpret_cast<char *>(&steps), sizeof(steps));
    if (!prompt || !steps || uint64_t(prompt) + steps - 1 > UINT32_MAX / MQA::Q)
      throw std::invalid_argument("invalid MQA fixture dimensions");
  }
  ze::Runtime rt;
  ze::Library lib(rt);
  Residency trunk(rt, weights, plan);
  MQA mqa{lib, trunk, 0};
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t E = MQA::E, D = MQA::D, Q = MQA::Q, budget = MQA::budget;
  constexpr uint32_t index_dim = 128, heads = 4, index_q = heads * index_dim;
  const size_t capacity = (prompt + 7) / 8 * 8;
  const uint32_t npp = (prompt + steps - 2) / KV_PAGE_CELLS + 1, pool = npp * KV_PAGE_CELLS;
  std::vector<void *> allocations;
  auto alloc = [&](size_t bytes, bool host = false) {
    allocations.push_back(host ? rt.alloc_host(bytes) : rt.alloc_device(0, bytes));
    return allocations.back();
  };
  auto bf16 = [&](size_t n) { return static_cast<uint16_t *>(alloc(n * 2)); };
  auto f32 = [&](size_t n) { return static_cast<float *>(alloc(n * 4)); };
  MQA::Scratch scratch{f32(8 * Q), f32(MQA::parts), bf16(capacity * Q), bf16(capacity * D),
                       bf16(capacity * D), bf16(capacity * Q), bf16(capacity * Q), f32(capacity * Q)};
  MQA::Selection selected{static_cast<uint32_t *>(alloc(capacity * budget * 4)),
                          static_cast<uint32_t *>(alloc(capacity * 4))};
  auto *input = bf16(capacity * E), *output = bf16(capacity * E);
  auto *pp = static_cast<PromptPlan *>(alloc(sizeof(PromptPlan), true));
  auto *sp = static_cast<StepPlan *>(alloc(sizeof(StepPlan), true));
  auto *counts = static_cast<uint32_t *>(alloc(capacity / 8 * 4, true));
  auto *pages = static_cast<uint32_t *>(alloc(npp * 4, true));
  // Reverse the pages so reading or writing logical positions as physical offsets fails.
  for (uint32_t p = 0; p < npp; p++) pages[p] = npp - 1 - p;
  *pp = {prompt, 0, 0, 0};
  *sp = {};
  sp->nrows = 1;
  MQA::Cache caches[2];
  for (auto &cache : caches) cache = {bf16(pool * D), bf16(pool * D), pages, npp, pool};
  uint16_t *index_caches[2]{};
  MQA::IndexScratch index_scratch{};
  if (sparse) {
    for (auto &p : index_caches) p = bf16(pool * index_dim);
    index_scratch = {bf16(capacity * E), bf16(capacity * index_q), bf16(capacity * index_dim),
                     bf16(capacity * heads), f32(capacity * pool), f32(capacity * budget)};
  }
  std::vector<char> stage(capacity * Q * 2);
  auto upload = [&](void *dst, size_t n) {
    in.read(stage.data(), n);
    list.copy(dst, stage.data(), n);
    list.synchronize();
  };
  auto save = [&](const void *src, size_t n, bool detail = false) {
    if (stage.size() < n) stage.resize(n);
    list.copy(stage.data(), src, n);
    list.synchronize();
    (detail ? attention : out).write(stage.data(), n);
  };
  auto transfer = [&](MQA::Cache cache, uint16_t *index_cache, uint32_t length, bool seed) {
    auto field = [&](uint16_t *base, uint32_t width) {
      for (uint32_t pos = 0; pos < length; pos += KV_PAGE_CELLS) {
        auto *p = base + pages[pos / KV_PAGE_CELLS] * KV_PAGE_CELLS * width;
        auto bytes = std::min(uint32_t(KV_PAGE_CELLS), length - pos) * width * 2;
        if (seed) upload(p, bytes);
        else save(p, bytes);
      }
    };
    field(cache.key, D);
    field(cache.value, D);
    if (sparse) field(index_cache, index_dim);
  };
  const bool time_prompt = sparse && std::getenv("NANO_ATTN_TIME");
  auto *ts = time_prompt ? static_cast<uint64_t *>(alloc(2 * sizeof(uint64_t), true)) : nullptr;
  auto benchmark = [&](uint32_t layer, const MQA::Cache &cache) {
    ze::List batch(rt, 0, ze::List::regular);
    batch.timestamp(ts);
    batch.barrier();
    batch.launch(lib.get(0, "attention_bf16", "p_attn_xmx"),
                 {scratch.qt, cache.pages, cache.key, cache.value, MQA::H, MQA::H, 1u, selected.cells,
                  selected.count, pp, scratch.prompt_context, cache.npp}, 1, (prompt + 7) / 8, 1, 256);
    batch.barrier();
    batch.timestamp(ts + 1);
    batch.close();
    const auto &card = rt.cards()[0];
    auto run = [&] {
      batch.execute();
      batch.synchronize();
      const auto ticks = (ts[1] - ts[0]) & card.timestamp_mask;
      if (!ticks || !card.timer_hz) throw std::runtime_error("invalid device timestamps");
      return double(ticks) / card.timer_hz;
    };
    double warmup = 0;
    while (warmup < 0.2) warmup += run();
    std::array<double, 9> times;
    for (auto &t : times) t = run() * 1e6;
    std::sort(times.begin(), times.end());
    std::printf("p_attn_xmx layer=%u prompt=%u isolated warmup_ms=%.2f samples=%zu launches/sample=1 "
                "us/launch min/median/max=%.3f/%.3f/%.3f\n",
                layer, prompt, warmup * 1e3, times.size(), times.front(), times[times.size() / 2], times.back());
  };
  uint32_t layers = 0, poison = 0x7fc07fc0;
  for (uint32_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '*') continue;
    ++layers;
    for (uint32_t step = 0; step < steps; ++step) {
      const uint32_t rows = step ? 1 : pp->n, length = pp->n + step, pos = length - rows;
      sp->rows[0].pos = pos;
      for (uint32_t r = 0; r < rows; r += 8) counts[r / 8] = std::min(8u, rows - r);
      upload(input, size_t(rows) * E * 2);
      for (unsigned mode = 0; mode < 2; ++mode) {
        auto &cache = caches[mode];
        auto *index_cache = index_caches[mode];
        if (!step || mode == 0) {
          for (auto *p : {cache.key, cache.value}) list.fill(p, &poison, 4, pool * D * 2);
          if (sparse) list.fill(index_cache, &poison, 4, pool * index_dim * 2);
          if (step) transfer(cache, index_cache, pos, true);
        }
        list.fill(selected.cells, &poison, 4, size_t(rows) * budget * 4);
        list.fill(selected.count, &poison, 4, rows * 4);
        list.fill(scratch.context, &poison, 4, size_t(rows) * Q * 2);
        if (!step) list.fill(scratch.prompt_context, &poison, 4, size_t(rows) * Q * 4);
        if (sparse) {
          list.fill(index_scratch.scores, &poison, 4, size_t(rows) * length * sizeof(float));
          mqa.select(list, i, rows, counts, pos, 0u, input, cache, index_cache, selected, index_scratch,
                     scratch.projection);
        } else {
          mqa.causal(list, pos, rows, selected);
        }
        mqa.record(list, i, rows, counts, step ? nullptr : pp, step ? sp : nullptr, input, cache, selected, scratch, output);
        save(output, size_t(rows) * E * 2);
        transfer(cache, index_cache, length, false);
        if (sparse) {
          save(index_scratch.query, rows * index_q * 2);
          save(index_scratch.weights, rows * heads * 2);
          save(index_scratch.scores, size_t(rows) * length * sizeof(float));
        }
        save(scratch.query, size_t(rows) * Q * 2, sparse);
        // The replay ABI records BF16 context even when Wo consumed FP32.
        if (!step)
          for (uint32_t r = 0; r < rows; r += 8)
            list.launch(lib.get(0, "common", "to_bf16_rows"),
                        {scratch.prompt_context + r * Q, Q, Q, counts + r / 8, scratch.context + r * Q},
                        Q / 64, counts[r / 8], 1, 64);
        save(scratch.context, size_t(rows) * Q * 2, sparse);
        save(selected.count, rows * 4);
        save(selected.cells, size_t(rows) * budget * 4);
        if (time_prompt && step == 0 && mode == 0) benchmark(i, cache);
      }
    }
    std::cout << "MQA layer=" << i << " prompt=" << prompt << " decode=" << steps - 1 << " isolated+chained\n";
  }
  if (layers != 8 || in.peek() != EOF) throw std::runtime_error("unexpected MQA coverage");
  out.close();
  if (sparse) attention.close();
  for (auto p : allocations) rt.free(p);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
