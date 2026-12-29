// Level 3 (docs/TESTING.md): the matrix-vector kernels of every weight type the engine reads on random blocks, and
// of every type the file holds on real rows of the model, in the runs layout, against ggml's CPU dequantisation of the
// same rows multiplied in double precision by the same a8 activations. Tolerance 1e-5 of the largest |reference|
// (TESTING.md, "Tolerances"). Also checks that the runs layout is a permutation of the file's blocks.
#include <cmath>
#include <cstring>
#include <random>
#include <set>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "models/shared/kernel_layout.h"
#include "models/shared/quant_ops.h"
#include "quant.h"
#include "quant_reference.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  ze::List up(rt, card, ze::List::immediate);
  up.copy(grids, codebooks().data(), QGRID_BYTES);
  up.synchronize();
  std::mt19937 rng(1234);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;

  // The kernels on rows x K of type blocks (the file's layout), named what.
  auto check = [&](uint32_t type, const std::string &what, const uint8_t *blocks, uint64_t rows, uint64_t K) {
    const uint64_t bpr = K / quant_block_values(type), n = rows * bpr;
    std::vector<uint8_t> runs(runs_bytes(type, n)), back(runs.size());
    to_runs(type, {{blocks, bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
    from_runs(type, runs.data(), n, back.data());
    EXPECT(std::memcmp(back.data(), blocks, back.size()) == 0, "%s: runs layout is not a permutation",
           ggml_type_label(type));

    // Reference rows from ggml.
    std::vector<float> wref(rows * K);
    ggml_get_type_traits((ggml_type)type)->to_float(blocks, wref.data(), (int64_t)(rows * K));

    const uint32_t step_lanes = model_ops::lanes_for(type, K);
    const bool steps = MATVEC_STEP_MODULE(type, step_lanes);
    const uint32_t ntok = steps ? 8 : 4;
    std::vector<uint8_t> act;
    const uint32_t capacity = steps ? 16 : ntok;
    std::vector<std::vector<uint8_t>> a8(capacity);
    for (uint32_t tk = 0; tk < capacity; tk++) {
      std::vector<float> x(K);
      for (auto &v : x) v = normal(rng) * (tk + 1);
      a8[tk] = test::quantize_a8(x);
      act.insert(act.end(), a8[tk].begin(), a8[tk].end());
    }
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    auto *dY = static_cast<float *>(rt.alloc_host(rows * capacity * sizeof(float)));
    auto *dN = static_cast<uint32_t *>(rt.alloc_host(sizeof(uint32_t)));  // the kernels read the token count here
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, act.data(), act.size());
    up.synchronize();

    // lanes 16, 8, 4 by matvec; then matvec_ks (ks > 0) with 8 lanes and K split 2, 4 and 8.
    const uint32_t cases[][2] = {{16, 0}, {8, 0}, {4, 0}, {8, 2}, {8, 4}, {8, 8}};
    for (const auto &[lanes, ks] : cases) {
      for (uint32_t nt : {1u, ntok}) {
        std::string mod = std::string("matvec_") + ggml_type_label(type) + "_l" + std::to_string(lanes);
        for (auto &c : mod) c = (char)std::tolower(c);
        uint32_t rows32 = (uint32_t)rows, bpr32 = (uint32_t)bpr, K32 = (uint32_t)K, stride = (uint32_t)a8[0].size();
        auto product = [&](const std::string &name, uint32_t count, uint32_t local_x = 64) {
          std::fill(dY, dY + rows * ntok, NAN);
          *dN = count;
          auto kernel = lib.get(card, mod, name);
          if (ks == 0) {
            uint32_t groups = (rows32 + local_x / lanes - 1) / (local_x / lanes);
            up.launch(kernel, {dW, rows32, bpr32, dA, K32, stride, dN, dY, rows32, grids}, groups, 1, 1, local_x);
          } else {
            up.launch(kernel, {dW, rows32, bpr32, dA, K32, stride, dN, dY, rows32, grids, ks},
                      (rows32 + 16 / lanes - 1) / (16 / lanes), 1, 1, 16 * ks);
          }
          up.synchronize();
        };
        product(ks ? "matvec_ks" : "matvec", nt);
        double maxerr = 0, maxref = 0;
        for (uint32_t tk = 0; tk < nt; tk++)
          for (uint64_t r = 0; r < rows; r++) {
            double ref = 0;
            for (uint64_t i = 0; i < K; i++) ref += (double)wref[r * K + i] * test::a8_value(a8[tk], K, i);
            maxref = std::max(maxref, std::fabs(ref));
            double e = std::fabs(ref - dY[tk * rows + r]);
            maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
          }
        double rel = maxerr / maxref;
        bool ok = rel <= 1e-5;
        failures += !ok;
        std::printf("%-8s %-28s rows %4llu x %5llu, lanes %2u, K split %u, tokens %u: max error %.2e %s\n",
                    ggml_type_label(type), what.c_str(), (unsigned long long)rows, (unsigned long long)K, lanes,
                    ks ? ks : 1, nt, rel, ok ? "ok" : "FAIL");

        // Compare each width-one entry with the same lane count and split checked against ggml above.
        if (nt != 1 || lanes != step_lanes || !lib.arch(card).prefer_hpg_short_matvec) continue;
        const auto layout = kernel_layout::select_quant_matvec(lib.arch(card), type, K32, rows32, 1);
        const auto &name = layout.entry;
        if (ks == 4 && lanes == 8 && rows <= 512 && MATVEC_STEP_MODULE(type, lanes)) {
          EXPECT(name == "matvec_ks_1", "%s: missing split width one", mod.c_str());
        } else if (!ks && lanes == 4 && (type == QT_IQ4_NL || type == QT_Q8_0)) {
          EXPECT(name == "matvec_step_1", "%s: missing short width one", mod.c_str());
        } else {
          continue;
        }
        std::vector<float> full(dY, dY + rows);
        for (uint32_t n : {0u, 1u}) {
          product(name, n, layout.local_x);
          EXPECT(std::memcmp(dY, full.data(), n * rows * sizeof(float)) == 0, "%s %s differs", mod.c_str(), name.c_str());
          for (uint64_t i = n * rows; i < ntok * rows; i++)
            EXPECT(std::isnan(dY[i]), "%s %s wrote past token %u", mod.c_str(), name.c_str(), n);
        }
      }
    }
    if (steps) {
      const uint32_t r = rows, b = bpr, k = K, stride = a8[0].size();
      auto product = [&](const std::string &mod, const std::string &name, uint32_t count, uint32_t groups,
                         uint32_t local_x) {
        *dN = count;
        std::fill_n(dY, capacity * r, NAN);
        up.launch(lib.get(card, mod, name), {dW, r, b, dA, k, stride, dN, dY, r, grids}, groups, 1, 1, local_x);
        up.synchronize();
      };
      const uint32_t group = 64 / step_lanes;
      product(model_ops::mv_module(type, step_lanes, capacity), "matvec", capacity, (r + group - 1) / group, 64);
      std::vector<float> full(dY, dY + capacity * r);
      for (uint32_t width : kStepWidths) {
        // Test the non-split entry even for matrices small enough to split K.
        const auto layout = kernel_layout::select_quant_matvec(lib.arch(card), type, k, r, width, 0);
        const auto &mod = layout.module;
        EXPECT(layout.entry != "matvec", "%s: missing width %u", mod.c_str(), width);
        for (uint32_t n = 0; n <= width; n++) {
          product(mod, layout.entry, n, layout.groups_n(r), layout.local_x);
          EXPECT(std::memcmp(dY, full.data(), n * r * sizeof(float)) == 0, "%s %s differs at %u", mod.c_str(),
                 layout.entry.c_str(), n);
          for (uint32_t i = n * r; i < capacity * r; i++)
            EXPECT(std::isnan(dY[i]), "%s %s wrote past token %u", mod.c_str(), layout.entry.c_str(), n);
        }
      }
    }
    // A shard need not start at token zero. Compare its selected logits to the same full-head rows.
    if (type == QT_Q6_K && rows > 8) {
      constexpr uint32_t first = 4096, count = 3;
      const uint32_t r = rows, k = K, b = bpr, stride = a8[0].size();
      auto *ids = static_cast<uint32_t *>(rt.alloc_host(count * sizeof(uint32_t)));
      ids[0] = first + 1; ids[1] = first + r / 2; ids[2] = first + r - 1;
      *dN = ntok;
      up.launch(lib.get(card, "matvec_q6_k_l8", "matvec"), {dW, r, b, dA, k, stride, dN, dY, r, grids},
                (r + 7) / 8, 1, 1, 64);
      up.synchronize();
      std::vector<float> full(dY, dY + ntok * r);
      std::fill_n(dY, ntok * r, NAN);
      up.launch(lib.get(card, "matvec_q6_k_l8", "matvec_indexed"),
                {dW, r, b, dA, k, stride, dN, dY, r, grids, ids, first, count}, 1, 1, 1, 64);
      up.synchronize();
      for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t i = 0; i < count; i++)
          failures += dY[t * r + i] != full[t * r + ids[i] - first];
        failures += !std::isnan(dY[t * r + count]);
      }
      rt.free(ids);
    }
    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dN);
  };

  // Leave a partial work-group for every lane count.
  for (uint32_t type : test::quant_types()) {
    const uint64_t rows = 301, K = 2560;
    std::vector<uint8_t> blocks = test::random_blocks(type, rows * K / quant_block_values(type), rng);
    check(type, "random blocks", blocks.data(), rows, K);
  }

  for (uint32_t type : {QT_IQ4_NL, QT_Q8_0})
    for (uint32_t K : {320u, 640u}) {
      auto blocks = test::random_blocks(type, 2560 * K / 32, rng);
      check(type, "shared down", blocks.data(), 2560, K);
    }

  for (uint32_t K : {512u, 2048u, 4096u}) {
    auto q8 = test::random_blocks(QT_Q8_0, 257 * K / 32, rng);
    check(QT_Q8_0, "tiled decode", q8.data(), 257, K);
  }

  for (uint32_t type : {QT_Q4_K, QT_Q5_K, QT_Q6_K, QT_IQ4_XS}) {
    auto blocks = test::random_blocks(type, 257 * 1024 / quant_block_values(type), rng);
    check(type, "short rows", blocks.data(), 257, 1024);
  }

  // Every quantised type of the file; the first tensor of each, by name order.
  std::string path = test::model_path();
  if (path.empty()) {
    std::printf("model not found under FLASH_MODEL_DIR: the file's rows not checked\n");
  } else {
    GgufModel model(path);
    std::set<uint32_t> types;
    for (auto &[name, ti] : model.tensors())
      if (quant_block_values(ti.type) > 1 && name.find("per_layer") == std::string::npos) types.insert(ti.type);
    for (uint32_t type : types) {
      const GgufTensor *t = nullptr;
      for (auto &[name, ti] : model.tensors())
        if (ti.type == type && name.find("per_layer") == std::string::npos) {
          t = &ti;
          break;
        }
      EXPECT(t, "no tensor of type %s", ggml_type_label(type));
      check(type, t->name, t->data, std::min<uint64_t>(t->shape[1], 1000), t->shape[0]);
    }
  }
  // One packed bit per row, across whole and rank-sliced expert products.
  for (uint32_t type : {QT_Q4_K, QT_Q5_K}) {
    const uint32_t field = quant_nfields(type) - 2;
    const uint32_t bytes = quant_field_size(type, field), rows = 8 * bytes;
    for (uint32_t K : {256u, 512u, 2048u}) {
      const uint32_t bpr = K / quant_block_values(type);
      auto blocks = test::random_blocks(type, rows * bpr, rng);
      for (uint32_t i = 0; i < rows * bpr; ++i) {
        auto *sc = blocks.data() + i * quant_block_bytes(type) + quant_field_offset(type, field);
        const uint32_t bit = i / bpr;
        std::memset(sc, 0, bytes);
        sc[bit / 8] = 1u << (bit % 8);
      }
      check(type, "one scale or minimum bit", blocks.data(), rows, K);
    }
  }
  EXPECT(failures == 0, "%d case(s) over tolerance", failures);
  std::printf("PASS\n");
  return 0;
}
