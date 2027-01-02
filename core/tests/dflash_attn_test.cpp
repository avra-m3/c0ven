// Level 3 (docs/TESTING.md): each DFlash 2 query tile reads its own heads and the right shared KV head.
// Compare the split and merge kernels with a direct softmax over each row's window. No model file.
#include <algorithm>
#include <cmath>
#include <string_view>

#include "models/qwen4/layout.h"
#include "models/shared/dflash_record.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

// A rank fills its own KV ring before it has a peer's block buffers.
void nano_context(ze::Runtime &rt, ze::Library &lib, ze::List &q) {
  constexpr uint32_t E = 256, dim = 128;
  constexpr shared::DflashShape shape{1, E, 4, 2, dim, 512, 4, 2, 64, 10000.f, 8, 1e-6f};
  shared::DflashCardBuffers d;
  shared::df_dimensions(d, shape, 0, 2, 1);
  auto zero = [&](const void *, size_t bytes) { return std::memset(rt.alloc_host(bytes), 0, bytes); };
  shared::df_scratch(d, shape, zero);
  d.cplan->nrows = 1;
  d.fc = static_cast<uint16_t *>(zero(nullptr, E * E * 2));
  d.hnorm = static_cast<float *>(rt.alloc_host(E * sizeof(float)));
  std::fill_n(d.hnorm, E, 1.f);
  const auto one = ggml_fp32_to_bf16(1.f).bits;
  std::fill_n(d.feat, E, one);
  for (uint32_t i = 0; i < E; ++i) d.fc[i * E + i] = one;
  auto &layer = d.layers.front();
  layer.kn = layer.qn = d.hnorm;
  layer.qkv = static_cast<uint16_t *>(zero(nullptr, (d.nq + 2) * dim * E * 2));
  for (uint32_t i = 0; i < 2 * dim; ++i) layer.qkv[(d.nq * dim + i) * E + i] = one;
  layer.rk = static_cast<uint16_t *>(zero(nullptr, shape.ring_len() * dim * 2));
  layer.rv = static_cast<uint16_t *>(zero(nullptr, shape.ring_len() * dim * 2));

  shared::DflashHostBuffers host(rt, shape, 2, 1, shared::DflashHostBuffers::Input::sharded, true);
  const shared::DflashRecorder recorder{lib, shape, "nano_dflash", 0, 0, 2};
  EXPECT(!host.staged, "unexpected host exchange for direct peers");
  recorder.record(q, d, 1, false, host.events, host.staged);
  q.synchronize();
  const auto expected = ggml_fp32_to_fp16(1.f);
  for (uint32_t i = 0; i < dim; ++i)
    EXPECT(layer.rk[i] == expected && layer.rv[i] == expected, "missing context K/V at %u", i);
  ze::List block(rt, 0, ze::List::regular);
  try {
    recorder.record(block, d, 1, true, host.events, host.staged);
    EXPECT(false, "two-rank block accepted without exchange buffers");
  } catch (const std::invalid_argument &) {
  }
}

// Exercise the Nano-specific boundaries with rejected context rows and both possible embedding shard widths.
void nano_io(ze::Runtime &rt, ze::Library &lib, ze::List &q, uint32_t taps) {
  constexpr uint32_t E = 3072;
  const uint32_t F = E * taps;
  auto bf = [&](size_t n) { return static_cast<uint16_t *>(rt.alloc_host(n * sizeof(uint16_t))); };
  auto *features = bf(4 * F), *packed = bf(2 * F), *head = bf(2 * E), *table = bf(3 * E);
  auto *h = static_cast<float *>(rt.alloc_host(2 * E * sizeof(float)));
  auto *ids = static_cast<uint32_t *>(rt.alloc_host(2 * sizeof(uint32_t)));
  auto *plan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
  *plan = {};
  plan->nrows = plan->nhead = 2;
  plan->rows[0].row0 = 1;
  plan->rows[1].row0 = 3;
  ids[0] = 2;
  ids[1] = 0;
  for (uint32_t i = 0; i < 4 * F; i++) features[i] = (uint16_t)i;
  for (uint32_t i = 0; i < 3 * E; i++) table[i] = 0x3800 + i;
  auto kernel = [&](const char *name) { return lib.get(0, "nano_dflash", name); };
  q.launch(kernel("df_gather"), {features, plan, packed}, F / 512, 2, 1, 64);
  q.synchronize();
  for (uint32_t r = 0; r < 2; r++)
    EXPECT(!std::memcmp(packed + r * F, features + plan->rows[r].row0 * F, F * 2), "Nano context row %u", r);
  for (uint32_t width : {E, E / 2}) {
    for (uint32_t base = 0; base < E; base += width)
      q.launch(kernel("df_embed"), {table, ids, plan, width, base, h, E}, width / 64, 2, 1, 64);
    q.launch(kernel("df_pack_head"), {h, plan, head}, E / 64, 2, 1, 64);
    q.synchronize();
    for (uint32_t r = 0; r < 2; r++)
      for (uint32_t i = 0; i < E; i++)
        EXPECT(head[r * E + i] == table[ids[r] * width + i % width], "Nano embedding %u row %u col %u", width, r, i);
  }
  for (auto *p : {features, packed, head, table}) rt.free(p);
  rt.free(h);
  rt.free(ids);
  rt.free(plan);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  nano_context(rt, lib, list);
  for (uint32_t taps : {2u, 5u}) nano_io(rt, lib, list, taps);
  auto check = [&](uint32_t dim, uint32_t tile, const char *module) {
    const bool small = std::string_view(module) != "qwen4exp_dflash";
    const uint32_t nkv = small ? 2 : 8;
    const uint32_t nq = nkv * tile * (small ? 2 : 1);
    const uint32_t splits = 5, stride = dim + 2, ring = splits * (dim / 2);
    const uint32_t rows = small ? 8 : 3, start = 63, end = start + rows;
    auto buf = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
    auto *q = buf(rows * nq * dim), *k = buf(end * nkv * dim), *v = buf(end * nkv * dim);
    auto *part = buf(rows * nq * splits * stride), *out = buf(rows * nq * dim);
    auto *outb = static_cast<uint16_t *>(rt.alloc_host(rows * nq * dim * 2));
    auto *plan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
    *plan = {};
    plan->nrows = rows;
    std::fill_n(q, rows * nq * dim, 0.0f);
    std::fill_n(k, end * nkv * dim, 0.0f);
    std::fill_n(out, rows * nq * dim, NAN);
    for (uint32_t r = 0; r < rows; r++) {
      plan->rows[r] = {0, start + r, 0, rows, r, 0, {0, 0}};
      for (uint32_t h = 0; h < nq; h++) q[(r * nq + h) * dim] = (r + h + 1) * 0.5f;
    }
    for (uint32_t i = 0; i < end; i++)
      for (uint32_t c = 0; c < nkv; c++) {
        k[(i * nkv + c) * dim] = std::sin(i * 0.12f + c);
        for (uint32_t d = 0; d < dim; d++) v[(i * nkv + c) * dim + d] = std::cos(i * 0.08f + c + d * 0.02f);
      }
    void *rk = k, *rv = v;
    {
      const size_t elements = (size_t)ring * nkv * dim;
      auto *kh = static_cast<ggml_fp16_t *>(rt.alloc_host(elements * sizeof(ggml_fp16_t)));
      auto *vh = static_cast<ggml_fp16_t *>(rt.alloc_host(elements * sizeof(ggml_fp16_t)));
      const uint32_t offset = ring - start;
      for (uint32_t r = 0; r < rows; r++) plan->rows[r].pos += offset, plan->rows[r].lo += offset;
      for (uint32_t i = 0; i < end; i++) {
        const size_t at = (size_t)((offset + i) % ring) * nkv * dim;
        for (uint32_t d = 0; d < nkv * dim; d++) {
          const size_t j = (size_t)i * nkv * dim + d;
          k[j] = ggml_fp16_to_fp32(kh[at + d] = ggml_fp32_to_fp16(k[j]));
          v[j] = ggml_fp16_to_fp32(vh[at + d] = ggml_fp32_to_fp16(v[j]));
        }
      }
      rk = kh;
      rv = vh;
    }
    for (bool causal : {false, true}) {
      plan->causal = causal ? 1u : 0u;
      std::fill_n(out, rows * nq * dim, NAN);
      list.launch(lib.get(0, module, "df_attn"), {q, rk, rv, nq, nkv, plan, part},
                  nq / tile, rows, splits, dim);
      list.launch(lib.get(0, module, "df_merge"), {nq, plan, part, out, outb, splits}, nq, rows, 1, dim);
      list.synchronize();
      for (uint32_t r = 0; r < rows; r++)
        for (uint32_t h = 0; h < nq; h++) {
          const uint32_t c = h / (nq / nkv);
          const uint32_t hi = causal ? start + r + 1 : end;
          double sums[DRAFT_MAX_HEAD_DIM]{}, weights = 0;
          for (uint32_t i = r; i < hi; i++) {
            const double w = std::exp(q[(r * nq + h) * dim] * k[(i * nkv + c) * dim] / std::sqrt((double)dim));
            weights += w;
            for (uint32_t d = 0; d < dim; d++) sums[d] += w * v[(i * nkv + c) * dim + d];
          }
          for (uint32_t d = 0; d < dim; d++)
            EXPECT(std::abs(out[(r * nq + h) * dim + d] - sums[d] / weights) < 1e-5,
                   "%s causal=%d row %u, head %u, dimension %u", module, (int)causal, r, h, d);
        }
    }
    for (auto p : {q, k, v, part, out}) rt.free(p);
    rt.free(rk);
    rt.free(rv);
    rt.free(plan);
    rt.free(outb);
  };
  for (const char *module : {"qwen4exp_dflash", "qwen4_35b_dflash", "nano_dflash"}) {
    check(32, 1, module);
    check(64, 3, module);
    check(96, 2, module);
    check(128, 4, module);
    check(256, 3, module);
  }
  return 0;
}
