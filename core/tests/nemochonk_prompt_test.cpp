// Paged prompt index scores and the chunked GDP recurrence against scalar references.
#include "nemochonk_chunk.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {
template <class T>
T *zeros(ze::Runtime &rt, size_t size) {
  auto *p = static_cast<T *>(rt.alloc_host(size * sizeof(T)));
  std::fill_n(p, size, T{});
  return p;
}

void chunk(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  using C = nano_ref::Chunk;
  const C ref;
  auto *x = zeros<float>(rt, C::rows * (4 * C::k + 3 * C::v));
  auto *gb = zeros<float>(rt, C::rows * 4);
  for (unsigned i = 0; i < C::steps; ++i) {
    auto *row = x + i / 3 * (4 * C::k + 3 * C::v);
    if (i % 3 == 2) row[C::query(i)] = 1;
    row[(1 + i % 3) * C::k + C::key(i)] = 1;
    for (unsigned c = 0; c < C::v; ++c) row[4 * C::k + i % 3 * C::v + c] = C::value(i, c);
    if (i % 3 == 0) gb[4 * (i / 3)] = std::log(C::decay(i));
    gb[4 * (i / 3) + 1 + i % 3] = .5f;
  }
  auto *pack = zeros<ggml_fp16_t>(rt, C::steps * C::width);
  auto *gates = zeros<float>(rt, C::steps * 2);
  auto *w = zeros<ggml_fp16_t>(rt, C::steps * C::k), *u = zeros<ggml_fp16_t>(rt, C::steps * C::v);
  auto *kt = zeros<ggml_fp16_t>(rt, C::chunks * C::k * 64), *inter = zeros<ggml_fp16_t>(rt, C::steps * C::v);
  auto *gam = zeros<float>(rt, C::chunks * 128), *state = zeros<float>(rt, C::v * C::k);
  auto *raw = zeros<float>(rt, C::rows * C::v);
  auto kernel = [&](const char *name) { return lib.get(0, "gdp_chunk", name); };
  constexpr uint64_t stride = C::steps;
  list.launch(kernel("p_gdp_pack_wy"), {x, 4 * C::k + 3 * C::v, gb, 1u, pack, gates}, 1, C::rows, 1, 128);
  list.launch(kernel("p_gdp_wy_prep"), {pack, C::width, gates, 1u, C::steps, w, u, stride, kt, gam, C::chunks},
              1, C::chunks, 1, 128);
  list.launch(kernel("p_gdp_state_recur"), {pack, C::width, w, u, stride, state, 1u, C::steps, inter, kt, gam, C::chunks},
              1, C::v / 32, 1, rt.cards()[0].is_hpg() ? 32 : 64);
  list.launch(kernel("p_gdp_intra_raw"), {pack, C::width, gates, u, stride, 1u, C::steps, inter, raw},
              1, C::chunks, 1, 64);
  list.synchronize();
  auto check = [](const char *name, const float *got, const std::vector<double> &want) {
    double peak = 0;
    for (double x : want) peak = std::max(peak, std::abs(x));
    for (size_t i = 0; i < want.size(); ++i)
      EXPECT(std::abs(got[i] - want[i]) <= 1e-5 * peak, "%s[%zu]: %g expected %g", name, i, got[i], want[i]);
  };
  check("chunk state", state, ref.state);
  check("chunk read", raw, ref.raw);
  for (auto *p : {pack, w, u, kt, inter}) rt.free(p);
  for (auto *p : {x, gb, gates, gam, state, raw}) rt.free(p);
}

void index_scores(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr unsigned rows = 7, length = 139, pages = (length + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  auto *pt = zeros<uint32_t>(rt, pages);
  auto *q = zeros<ggml_bf16_t>(rt, rows * 512), *w = zeros<ggml_bf16_t>(rt, rows * 4);
  auto *keys = zeros<ggml_bf16_t>(rt, pages * KV_PAGE_CELLS * 128);
  auto *scores = zeros<float>(rt, rows * length);
  for (unsigned p = 0; p < pages; ++p) pt[p] = pages - 1 - p;
  for (unsigned j = 0; j < rows * 4; ++j) {
    w[j] = ggml_fp32_to_bf16(int(j % 7) - 3);
    q[128 * j + (j * 37 % 128)] = ggml_fp32_to_bf16(1);
  }
  for (unsigned i = 0; i < pages * KV_PAGE_CELLS * 128; ++i) keys[i] = ggml_fp32_to_bf16(int(i % 19) - 9);
  for (unsigned cards : {1u, 2u})
    for (unsigned card = 0; card < cards; ++card) {
      std::fill_n(scores, rows * length, NAN);
      list.launch(lib.get(0, "index_bf16", "index_scores_xmx"),
                  {q, keys, w, pt, pages, 0u, rows, length, scores, cards, card},
                  (length + 63) / 64, (rows + 3) / 4, 1, 64);
      list.synchronize();
      for (unsigned r = 0; r < rows; ++r) {
        unsigned i = 0;
        for (unsigned pos = 0; pos < length; ++pos) {
          const auto page = pos / KV_PAGE_CELLS;
          if (page % cards != card) continue;
          const auto cell = kv_cell(pt[page] / cards, pos);
          double want = 0;
          for (unsigned h = 0; h < 4; ++h) {
            const unsigned j = 4 * r + h;
            const float dot = ggml_bf16_to_fp32(keys[cell * 128 + (j * 37 % 128)]);
            want += ggml_bf16_to_fp32(w[j]) * std::max(dot, 0.f) / (2 * std::sqrt(128.));
          }
          EXPECT(std::abs(scores[r * length + i] - want) < 1e-6, "index card %u/%u row %u key %u", card, cards, r, i);
          ++i;
        }
        for (; i < length; ++i) EXPECT(std::isnan(scores[r * length + i]), "index wrote beyond local keys");
      }
    }
  for (auto *p : {q, w, keys}) rt.free(p);
  rt.free(pt);
  rt.free(scores);
}
}  // namespace

void check_prompt(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  chunk(rt, lib, list);
  index_scores(rt, lib, list);
}
