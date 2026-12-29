// Level 3 (docs/TESTING.md): the decode kernels that take more than 8 of a step's rows, and their builds for steps of
// up to 8 (_r8). layer.cl's moe_group puts every cached assignment of a step of up to its build's rows in one group of
// at most MOE_GROUP_MAX, an expert more rows route to split in order of its assignments; common.cl's mv_xmx_bf16 gives
// rows 0 to 7 the same bits in both builds and at every row count, and every row within 2e-3 of the largest
// |reference| (TESTING.md, "Tolerances").
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "models/shared/kernel_layout.h"
#include "moe_tile.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

float from_bf16(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Group {
  int32_t slot;
  std::vector<uint32_t> asg;
};

// moe_group's groups on the host: in order of each group's first assignment.
std::vector<Group> host_groups(const std::vector<int32_t> &slots, uint32_t n) {
  std::vector<Group> out;
  for (uint32_t a = 0; a < n; a++) {
    const int32_t s = slots[a];
    if (s < 0) continue;
    int at = -1;
    for (int g = (int)out.size() - 1; g >= 0; g--)
      if (out[g].slot == s) {
        at = g;
        break;
      }
    if (at < 0 || out[at].asg.size() == MOE_GROUP_MAX) {
      out.push_back({s, {}});
      at = (int)out.size() - 1;
    }
    out[at].asg.push_back(a);
  }
  return out;
}

// Compare each exchange with a scalar reference and the split path with the fused kernel, including inactive rows.
void check_combine(ze::Runtime &rt, ze::Library &lib, ze::List &L, uint32_t card) {
  constexpr uint32_t W = STEP_MAX_ROWS, N = W * Q_HC_DIM, stride = Q_HC_LR + Q_HC;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  *plan = {};
  std::mt19937 rng(290);
  std::uniform_real_distribution<float> sample(-1, 1);
  auto values = [&](size_t n) {
    auto *p = static_cast<float *>(rt.alloc_host(n * sizeof(float)));
    std::generate_n(p, n, [&] { return sample(rng); });
    return p;
  };
  auto *P = values(2 * W * Q_EMBD), *inj = values(W * stride), *gamma = values(Q_HC_DIM);
  auto *initial = values(N), *R = values(N), *out = values(N);
  auto *bf = static_cast<uint16_t *>(rt.alloc_host(N * sizeof(uint16_t)));
  P[0] = P[W * Q_EMBD] = initial[0] = -0.0f;
  gamma[0] = 1.0f;
  for (uint32_t cards : {1u, 2u}) {
    for (uint32_t rows : {1u, 7u, 8u, 13u, 16u}) {
      plan->nrows = rows;
      const uint32_t width = rows <= STEP_NARROW_ROWS ? STEP_NARROW_ROWS : W;
      const char *module = width == W ? "qwen4exp" : "qwen4exp_r8";
      auto reset = [&] {
        std::copy_n(initial, N, R);
        std::fill_n(out, N, -100.0f);
        std::fill_n(bf, N, 0xbeef);
      };
      reset();
      L.launch(lib.get(card, module, "hc_combine_norm"), {P, cards, W, inj, stride, gamma, plan, R, out, bf},
               Q_HC, width, 1, 256);
      L.synchronize();
      EXPECT(R[0] == 0 && std::signbit(R[0]) && bf[0] == 0x8000, "lost negative zero with %u cards", cards);
      for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t s = 0; s < Q_HC; s++) {
          const double g = 2.0 / (1.0 + std::exp(-0.25 * inj[r * stride + s]));
          const size_t base = r * Q_HC_DIM + s * Q_EMBD;
          double ss = 0;
          for (uint32_t i = 0; i < Q_EMBD; i++) {
            double y = P[r * Q_EMBD + i];
            if (cards == 2) y += P[(W + r) * Q_EMBD + i];
            const double v = initial[base + i] + g * y;
            EXPECT(std::abs(R[base + i] - v) < 1e-6, "combine at %zu", base + i);
            ss += v * v;
          }
          const double rs = 1.0 / std::sqrt(ss / Q_EMBD + Q_EPS);
          for (uint32_t i = 0; i < Q_EMBD; i++) {
            const size_t j = base + i;
            const double v = R[j] * rs * gamma[s * Q_EMBD + i];
            EXPECT(std::abs(out[j] - v) < 1e-5 && bf[j] == to_bf16(out[j]), "norm at %zu", j);
          }
        }
      }
      for (uint32_t i = rows * Q_HC_DIM; i < N; i++)
        EXPECT(R[i] == initial[i] && out[i] == -100.0f && bf[i] == 0xbeef, "inactive output %u", i);

      if (kernel_layout::select_hc_combine(lib.arch(card)) != kernel_layout::HcCombineMode::split_pair) continue;
      std::vector<float> ref_R(R, R + N), ref_out(out, out + N);
      std::vector<uint16_t> ref_bf(bf, bf + N);
      reset();
      L.launch(lib.get(card, module, "hc_combine_pair"), {P, cards, W, inj, stride, plan, R}, Q_EMBD / 64, width, 1, 64);
      L.launch(lib.get(card, module, "rms_norm"), {R, gamma, plan, out, bf}, Q_HC, width, 1, 256);
      L.synchronize();
      EXPECT(!std::memcmp(R, ref_R.data(), N * sizeof(float)), "split residual: %u cards, %u rows", cards, rows);
      EXPECT(!std::memcmp(out, ref_out.data(), N * sizeof(float)), "split norm: %u cards, %u rows", cards, rows);
      EXPECT(!std::memcmp(bf, ref_bf.data(), N * sizeof(uint16_t)), "split BF16: %u cards, %u rows", cards, rows);
    }
  }
}

// Single-subgroup work-groups must match 4-subgroup matvec_bf16 bit for bit, leaving padding intact.
void check_matvec_bf16(ze::Runtime &rt, ze::Library &lib, ze::List &L, uint32_t card) {
  constexpr uint32_t rows = 37, K = 256, max_t = 5, stride = rows + 5;
  const size_t out_n = (size_t)max_t * stride;
  std::mt19937 rng(291);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *W = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)rows * K * sizeof(uint16_t)));
  auto *X = static_cast<float *>(rt.alloc_device(card, (size_t)max_t * K * sizeof(float)));
  auto *ref = static_cast<float *>(rt.alloc_host(out_n * sizeof(float)));
  auto *got = static_cast<float *>(rt.alloc_host(out_n * sizeof(float)));
  std::vector<uint16_t> hW((size_t)rows * K);
  std::vector<float> hX((size_t)max_t * K);
  for (auto &v : hW) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : hX) v = normal(rng);
  L.copy(W, hW.data(), hW.size() * sizeof(uint16_t));
  L.copy(X, hX.data(), hX.size() * sizeof(float));
  L.synchronize();
  auto kern = lib.get(card, "common_r8", "matvec_bf16");
  constexpr float sentinel = -12345.0f;
  for (uint32_t lpr : {2u, 4u, 8u, 16u}) {
    for (uint32_t ntok : {1u, 5u}) {
      std::fill_n(ref, out_n, sentinel);
      std::fill_n(got, out_n, sentinel);
      L.launch(kern, {W, rows, K, X, K, ntok, ref, stride, 0u, 1.0f, lpr},
               (rows + 64u / lpr - 1u) / (64u / lpr), 1, 1, 64u);
      L.launch(kern, {W, rows, K, X, K, ntok, got, stride, 0u, 1.0f, lpr},
               (rows + 16u / lpr - 1u) / (16u / lpr), 1, 1, 16u);
      L.synchronize();
      EXPECT(!std::memcmp(ref, got, out_n * sizeof(float)), "matvec_bf16 single-SG mismatch lpr=%u ntok=%u", lpr,
             ntok);
      for (uint32_t t = 0; t < ntok; t++)
        for (uint32_t r = rows; r < stride; r++)
          EXPECT(got[t * stride + r] == sentinel, "matvec_bf16 wrote padding t=%u r=%u", t, r);
    }
  }
  rt.free(got);
  rt.free(ref);
  rt.free(X);
  rt.free(W);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;
  check_combine(rt, lib, L, card);
  check_matvec_bf16(rt, lib, L, card);

  // Every hidden row has one nonzero coordinate at its own index. The source map reverses all 16.
  {
    constexpr uint32_t H = Q_HC_DIM, W = STEP_MAX_ROWS;
    auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
    auto *hidden = static_cast<float *>(rt.alloc_host((size_t)W * H * sizeof(float)));
    auto *scale = static_cast<float *>(rt.alloc_host(H * sizeof(float)));
    auto *out = static_cast<float *>(rt.alloc_host((size_t)W * H * sizeof(float)));
    std::fill_n(hidden, (size_t)W * H, 0.0f);
    std::fill_n(scale, H, 1.0f);
    uint64_t map = 0;
    for (uint32_t r = 0; r < W; r++) {
      hidden[(size_t)r * H + r] = 1;
      map |= q_mtp_pack_row(r, W - 1 - r);
    }
    *plan = {};
    plan->nrows = W;
    plan->pad = (uint32_t)map;
    plan->pad2[0] = (uint32_t)(map >> 32);
    L.launch(lib.get(card, "qwen4exp", "mtp_norm_h"), {hidden, scale, 1u, plan, out}, W, 1, 1, 256);
    L.synchronize();
    for (uint32_t r = 0; r < W; r++)
      EXPECT(out[(size_t)r * H + W - 1 - r] > 0, "wrong hidden input for MTP row %u", r);
  }

  // moe_group: expert slot 5 in every row, slot 7 in the first 12 rows, the rest distinct, every other row's last a
  // miss.
  for (uint32_t used : {uint32_t{Q_USED}, 8u}) {
    auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
    auto *slots = static_cast<int32_t *>(rt.alloc_host(STEP_MAX_ROWS * used * 4));
    auto *groups = static_cast<MoeGroup *>(rt.alloc_host(STEP_MAX_ROWS * used * sizeof(MoeGroup)));
    auto *ngroups = static_cast<uint32_t *>(rt.alloc_host(4));
    std::vector<int32_t> s(STEP_MAX_ROWS * used);
    for (uint32_t r = 0; r < STEP_MAX_ROWS; r++)
      for (uint32_t k = 0; k < used; k++) {
        int32_t v = 100 + (int32_t)(r * used + k);
        if (k == 0) v = 5;
        if (k == 1 && r < 12) v = 7;
        if (k == used - 1 && r % 2) v = -1;
        s[r * used + k] = v;
      }
    std::memcpy(slots, s.data(), s.size() * 4);
    // The build for steps of up to 8 rows and the one for 16, each up to its rows.
    const struct {
      const char *module;
      uint32_t rows;
    } builds[] = {{used == Q_USED ? "qwen4exp_r8" : "qwen4_35b_r8", STEP_NARROW_ROWS},
                  {used == Q_USED ? "qwen4exp" : "qwen4_35b", STEP_MAX_ROWS}};
    for (const auto &b : builds)
      for (uint32_t nrows : {1u, 8u, 9u, 12u, 16u}) {
        if (nrows > b.rows) continue;
        std::memset(plan, 0, sizeof(StepPlan));
        plan->nrows = nrows;
        std::memset(groups, 0xff, STEP_MAX_ROWS * used * sizeof(MoeGroup));
        L.launch(lib.get(card, b.module, "moe_group"), {slots, plan, groups, ngroups}, 1, 1, 1,
                 MOE_GROUP_WG(b.rows));
        L.synchronize();
        const std::vector<Group> want = host_groups(s, nrows * used);
        if (*ngroups != want.size()) {
          std::printf("FAIL moe_group (%s), %u rows: %u groups, want %zu\n", b.module, nrows, *ngroups, want.size());
          failures++;
          continue;
        }
        for (size_t g = 0; g < want.size(); g++) {
          bool ok = groups[g].slot == want[g].slot && groups[g].n == want[g].asg.size();
          for (uint32_t i = 0; ok && i < groups[g].n; i++) ok = groups[g].asg[i] == want[g].asg[i];
          if (!ok) {
            std::printf("FAIL moe_group (%s), %u rows: group %zu (slot %d, %u assignments)\n", b.module, nrows, g,
                        groups[g].slot, groups[g].n);
            failures++;
            break;
          }
        }
      }
    rt.free(plan);
    rt.free(slots);
    rt.free(groups);
    rt.free(ngroups);
  }

  // Each split has its own rounding. Compare every prefix to its full tile, including the last partial column.
  for (auto [N, K] : {std::pair{257u, 2048u}, {513u, 2560u}, {128u, 3072u}, {260u, 8192u}}) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<uint16_t> W((size_t)N * K), X((size_t)STEP_MAX_ROWS * K);
    for (auto &w : W) w = to_bf16(normal(rng) * 0.05f);
    for (auto &x : X) x = to_bf16(normal(rng));
    const size_t size = (size_t)STEP_MAX_ROWS * N;
    std::vector<double> ref(size);
    double big = 0, worst = 0;
    for (size_t i = 0; i < size; ++i) {
      for (uint32_t k = 0; k < K; ++k)
        ref[i] += (double)from_bf16(W[i % N * K + k]) * from_bf16(X[i / N * K + k]);
      big = std::max(big, std::abs(ref[i]));
    }

    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
    auto *ntok = static_cast<uint32_t *>(rt.alloc_host(4));
    auto *y = static_cast<float *>(rt.alloc_host((size + N) * sizeof(float)));
    auto *peer = static_cast<float *>(rt.alloc_host((size + N) * sizeof(float)));
    auto *yb = static_cast<uint16_t *>(rt.alloc_host((size + N) * sizeof(uint16_t)));
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dX, X.data(), X.size() * 2);
    L.synchronize();
    for (uint32_t ks : {1u, 2u, 4u, 8u, 16u}) {
      // The compact kernel starts its DPAS blocks separately on Xe-HPG. Compare like with like.
      std::vector<float> full, compact_full;
      auto run = [&](const char *module, uint32_t n, bool compact) {
        *ntok = n;
        std::fill_n(y, size + N, NAN);
        std::fill_n(peer, size + N, NAN);
        std::fill_n(yb, size + N, 0x7fc0);
        const auto kernel = lib.get(card, module, compact ? "mv_xmx_bf16_ks" : "mv_xmx_bf16");
        if (compact)
          L.launch(kernel, {dW, N, K, K, dX, ntok, y, N, 0u, 1.f, ks, yb, N, peer}, (N + 15) / 16, 1, 1, 16 * ks);
        else
          L.launch(kernel, {dW, N, K, K, dX, ntok, y, N, 0u, 1.f, N, ks, yb}, (N + 15) / 16, 1, 1, 16 * ks);
        L.synchronize();
        for (size_t i = 0; i < n * N; ++i) {
          EXPECT(std::isfinite(y[i]) && yb[i] == to_bf16(y[i]), "missing or misrounded output at %zu", i);
          worst = std::max(worst, std::abs(ref[i] - y[i]));
        }
        for (size_t i = n * N; i < size + N; ++i)
          EXPECT(std::isnan(y[i]) && std::isnan(peer[i]) && yb[i] == 0x7fc0, "wrote past %u rows at %zu", n, i);
        const auto bytes = size_t(n) * N * sizeof(float);
        if (compact) EXPECT(!std::memcmp(y, peer, bytes), "second destination differs at %u rows", n);
        auto &prefix = compact ? compact_full : full;
        if (prefix.empty()) prefix.assign(y, y + n * N);
        EXPECT(!std::memcmp(prefix.data(), y, bytes), "%s compact=%d split=%u rows=%u", module, compact, ks, n);
      };
      for (uint32_t n = STEP_MAX_ROWS; n > 0; --n) {
        run("common", n, false);
        if (n > STEP_NARROW_ROWS) continue;
        run("common_r8", n, false);
        if (ks <= 8) run("common_r8", n, true);
      }
    }
    std::printf("mv_xmx_bf16 %ux%u: max error %g of %g\n", N, K, worst, big);
    EXPECT(worst <= 2e-3 * big, "BF16 product exceeds tolerance");
    rt.free(yb);
    rt.free(peer);
    rt.free(y);
    rt.free(ntok);
    rt.free(dX);
    rt.free(dW);
  }

  if (failures) return 1;
  std::printf("step_rows_test: ok\n");
  return 0;
}
