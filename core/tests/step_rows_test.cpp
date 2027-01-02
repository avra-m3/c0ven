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
#include "models/shared/qwen-family/runtime.h"
#include "moe_tile.h"
#include "step.h"
#include "quant_reference.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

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

void check_cache(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t card) {
  struct Heads {
    StepPlan plan;
    SlotRope rope;
    PromptPlan runs[PROMPT_MAX_RUNS];
    uint32_t pos[4], where;
    float k[Q_ATT_D], v[Q_ATT_D], norm[Q_ATT_D];
    alignas(16) uint8_t kc[KV_HEAD_BYTES], vc[KV_HEAD_BYTES], kh[KV_HEAD_BYTES], vh[KV_HEAD_BYTES];
  };
  auto *p = static_cast<Heads *>(rt.alloc_host(sizeof(Heads)));
  *p = {};
  p->plan.nrows = p->runs[0].n = 1;
  uint8_t expected[KV_HEAD_BYTES] = {};
  // Leave one block zero. Vary the location of the maximum across the sub-groups of each other block.
  for (uint32_t i = 0; i < Q_ATT_D; ++i) {
    p->norm[i] = 1.0f;
    p->k[i] = float(i % 7) - 3;
    const uint32_t b = i / 32, j = i % 32;
    if (!b) continue;
    const auto v = j == b * 11 % 32 ? -127 : (int)j - 16;
    p->v[i] = float(v * (1 << b));
    expected[b * Q8_BLOCK + 1] = uint8_t((15 + b) << 2);
    expected[b * Q8_BLOCK + 2 + j] = uint8_t(v);
  }
  for (bool exp : {false, true})
    for (bool prompt : {false, true}) {
      std::memset(p->vc, 0x55, KV_HEAD_BYTES);
      std::memset(p->vh, 0xaa, KV_HEAD_BYTES);
      std::memset(p->kc, 0x55, KV_HEAD_BYTES);
      std::memset(p->kh, 0xaa, KV_HEAD_BYTES);
      if (prompt)
        list.launch(lib.get(card, exp ? "qwen4exp_prompt" : "qwen4_35b_prompt", "p_attn_prep"),
                    {&p->k[0], &p->k[0], &p->v[0], &p->norm[0], &p->norm[0], 0u, 1u, &p->kc[0], &p->vc[0],
                     nullptr, 1u, &p->runs[0], &p->pos[0], 4u, &p->k[0], 0u, &p->kh[0], &p->vh[0], &p->where,
                     1.0f, 0u, 0u}, 1, 1, 1, Q_ATT_D);
      else
        list.launch(lib.get(card, exp ? "qwen4exp" : "qwen4_35b", "attn_prep_staged"),
                    {&p->k[0], &p->k[0], &p->v[0], &p->norm[0], &p->norm[0], 0u, 1u, &p->kc[0], &p->vc[0],
                     nullptr, 1u, &p->plan, &p->rope, &p->kh[0], &p->vh[0], &p->where, 1.0f, 0u, 0u}, 1, 1, 1, Q_ATT_D);
      list.synchronize();
      EXPECT(std::memcmp(p->kh, p->kc, KV_HEAD_BYTES) == 0, "resident keys differ from staging");
      EXPECT(std::memcmp(p->vh, p->vc, KV_HEAD_BYTES) == 0, "resident values differ from staging");
      EXPECT(std::memcmp(p->vh, expected, KV_HEAD_BYTES) == 0, "packed Q8 values or scales differ");
    }
  rt.free(p);
}

void check_stream(ze::Runtime &rt, ze::Library &lib, ze::List &list, uint32_t card) {
  struct Claim {
    StepPlan plan;
    uint32_t cells[3], n, where[3], spage[3], ref[3], mark[3], state[5], miss[6], flags[2], req[5];
  };
  auto *p = static_cast<Claim *>(rt.alloc_host(sizeof(Claim)));
  for (auto module : {"qwen4exp", "qwen4_35b"}) {
    auto reset = [&](uint32_t ring, uint32_t epoch) {
      *p = {};
      p->plan.nrows = 1;
      p->plan.step = 6;
      p->plan.rows[0].pos = 8;
      p->n = 3;
      for (uint32_t i = 0; i < 3; ++i) {
        p->cells[i] = i * KV_PAGE_CELLS;
        p->where[i] = p->spage[i] = KV_NO_PAGE;
        p->ref[i] = epoch;
      }
      p->state[1] = epoch;
      p->state[4] = ring;
    };
    auto claim = [&](uint32_t capacity, bool staged) {
      ++p->plan.step;
      const StepIn row{0, p->plan.rows[0].pos};
      uint32_t covered[]{0};
      EXPECT(qwen_family::begin_kv_claim({&row, 1}, 32, covered, p->flags, 1), "skipped claim");
      if (staged)
        list.launch(lib.get(card, module, "kvs_claim_staged"),
                    {nullptr, 3u, 3u, &p->cells[0], &p->n, &p->plan, &p->where[0], &p->spage[0],
                     &p->ref[0], &p->mark[0], &p->state[0], 0u, &p->miss[0], capacity, &p->req[0], &p->flags[1]}, 1, 1, 1, 1024);
      else
        list.launch(lib.get(card, module, "kvs_claim"),
                    {nullptr, 3u, 3u, &p->cells[0], &p->n, &p->plan, &p->where[0], &p->spage[0],
                     &p->ref[0], &p->mark[0], &p->state[0], 0u, &p->miss[0], capacity, &p->flags[1]}, 1, 1, 1, 1024);
      list.synchronize();
      if (staged) EXPECT(p->req[0] == p->plan.step && p->req[1] == p->state[2], "missing claim doorbell");
    };
    reset(3, UINT32_MAX);
    claim(3, false);
    EXPECT(!p->flags[1] && p->state[1] == 2 && p->state[2] == 3 && p->n == 3, "claim epoch wrapped");
    for (uint32_t i = 0; i < 3; ++i)
      EXPECT(p->where[i] < 3 && p->spage[p->where[i]] == i, "claim map mismatch");
    reset(3, 1);
    claim(2, true);
    EXPECT(p->flags[1] && !p->n && !p->state[2], "claim overflow exposed a missing page");
    p->n = 3;
    claim(3, true);
    EXPECT(!p->flags[1] && p->n == 3 && p->state[2] == 3, "staged claim failed after overflow");
    reset(2, 1);
    claim(3, true);
    EXPECT(p->flags[1] && !p->n && p->state[2] == 2, "exhausted ring did not stop");
    p->n = 2;
    claim(3, false);
    EXPECT(!p->flags[1] && p->n == 2 && p->where[0] < 2 && p->where[1] < 2, "failed to reclaim a partial ring");
  }
  rt.free(p);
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
            EXPECT(std::abs(out[j] - v) < 1e-5 && bf[j] == test::to_bf16(out[j]), "norm at %zu", j);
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
  for (auto &v : hW) v = test::to_bf16(normal(rng) * 0.05f);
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
      for (uint32_t t = 0; t < max_t; t++) {
        for (uint32_t r = 0; r < stride; r++) {
          const float v = got[t * stride + r];
          if (t < ntok && r < rows)
            EXPECT(std::isfinite(v) && v != sentinel, "matvec_bf16 missing or invalid output lpr=%u t=%u r=%u",
                   lpr, t, r);
          else
            EXPECT(v == sentinel, "matvec_bf16 wrote inactive output t=%u r=%u", t, r);
        }
      }
    }
  }
  rt.free(got);
  rt.free(ref);
  rt.free(X);
  rt.free(W);
}

// Xe-HPG SIMD16 block-read BF16 matvec and HC up-mix kernels against double-precision references.
void check_hpg_bf16(ze::Runtime &rt, ze::Library &lib, ze::List &L, uint32_t card) {
  std::mt19937 rng(297);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  *plan = {};
  struct Shape {
    uint32_t rows, K, post_rows, mode, stride;
    float scale;
    bool yb;
  };
  for (Shape s : {Shape{324, 10240, 320, 1, 324, 0.25f, true},
                  Shape{513, 2560, 513, 0, 513, 1.0f, false},
                  Shape{320, 256, 320, 2, 324, 0.5f, true},
                  Shape{1025, 2560, 1025, 0, 1025, 1.0f, false},
                  Shape{1025, 112, 1025, 0, 1030, 1.0f, true}}) {
    std::vector<uint16_t> hW((size_t)s.rows * s.K), hX((size_t)STEP_MAX_ROWS * s.K);
    for (auto &v : hW) v = test::to_bf16(normal(rng) * 0.05f);
    for (auto &v : hX) v = test::to_bf16(normal(rng));
    const size_t y_n = (size_t)STEP_MAX_ROWS * s.stride, yb_n = (size_t)STEP_MAX_ROWS * s.post_rows;
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, hW.size() * 2));
    auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, hX.size() * 2));
    auto *dY = static_cast<float *>(rt.alloc_host(y_n * sizeof(float)));
    auto *dYb = static_cast<uint16_t *>(rt.alloc_host(yb_n * sizeof(uint16_t)));
    L.copy(dW, hW.data(), hW.size() * 2);
    L.copy(dX, hX.data(), hX.size() * 2);
    L.synchronize();
    const auto mv = kernel_layout::select_mv_xmx(lib.arch(card), s.rows, s.K);
    auto *counts = static_cast<uint32_t *>(rt.alloc_host(2 * sizeof(uint32_t)));
    counts[0] = 8;
    counts[1] = 5;
    auto narrow = [&](uint32_t i, uint32_t tiles) {
      L.launch(lib.get(card, "common_r8", mv.entry),
               {dW, s.rows, s.K, s.K, dX + i * 8 * s.K, counts + i, dY + i * 8 * s.stride, s.stride,
                s.mode, s.scale, s.post_rows, mv.ksplit, s.yb ? dYb + i * 8 * s.post_rows : nullptr},
               mv.groups_n(s.rows), tiles, 1, mv.local_x);
    };
    std::fill_n(dY, y_n, 0.f);
    std::fill_n(dYb, yb_n, 0);
    narrow(0, 1);
    narrow(1, 1);
    L.synchronize();
    const std::vector<float> separate(dY, dY + y_n);
    const std::vector<uint16_t> separate_bf16(dYb, dYb + yb_n);
    std::fill_n(dY, y_n, 0.f);
    std::fill_n(dYb, yb_n, 0);
    narrow(0, 2);
    L.synchronize();
    EXPECT(!std::memcmp(dY, separate.data(), y_n * sizeof(float)) &&
               !std::memcmp(dYb, separate_bf16.data(), yb_n * sizeof(uint16_t)),
           "%s batched tile or tail differs", mv.entry);
    rt.free(counts);
    constexpr float sentinel = -12345.0f;
    for (uint32_t ntok : {1u, 5u, 8u, 12u}) {
      plan->nrows = ntok;
      const char *mod = ntok <= STEP_NARROW_ROWS ? "common_r8" : "common";
      std::fill_n(dY, y_n, sentinel);
      std::fill_n(dYb, yb_n, 0xbeef);
      L.launch(lib.get(card, mod, mv.entry),
               {dW, s.rows, s.K, s.K, dX, &plan->nrows, dY, s.stride, s.mode, s.scale, s.post_rows, mv.ksplit,
                s.yb ? dYb : nullptr},
               mv.groups_n(s.rows), 1, 1, mv.local_x);
      L.synchronize();
      double big = 0, worst = 0;
      for (uint32_t t = 0; t < ntok; t++) {
        for (uint32_t r = 0; r < s.rows; r++) {
          double ref = 0.0;
          for (uint32_t k = 0; k < s.K; k++)
            ref += (double)test::from_bf16(hW[(size_t)r * s.K + k]) * test::from_bf16(hX[(size_t)t * s.K + k]);
          if (r < s.post_rows) {
            ref *= s.scale;
            if (s.mode == 1) ref = ref / (1.0 + std::exp(-ref));
            if (s.mode == 2) ref = 1.0 / (1.0 + std::exp(-ref));
          }
          const float got = dY[(size_t)t * s.stride + r];
          const double err = std::abs(ref - got);
          EXPECT(std::isfinite(err), "%s non-finite error at t=%u r=%u", mv.entry, t, r);
          big = std::max(big, std::abs(ref));
          worst = std::max(worst, err);
          if (s.yb && r < s.post_rows)
            EXPECT(dYb[(size_t)t * s.post_rows + r] == test::to_bf16(got), "%s yb mismatch", mv.entry);
        }
        for (uint32_t r = s.rows; r < s.stride; r++)
          EXPECT(dY[(size_t)t * s.stride + r] == sentinel, "%s wrote stride padding", mv.entry);
      }
      EXPECT(worst <= 1e-4 * std::max(1.0, big), "%s %ux%u T=%u max err %g of %g", mv.entry, s.rows, s.K, ntok,
             worst, big);
    }
    rt.free(dYb);
    rt.free(dY);
    rt.free(dX);
    rt.free(dW);
  }
  struct UpCase {
    const char *mod;
    uint32_t embd, hc_lr;
  };
  for (UpCase uc : {UpCase{"qwen4exp", Q_EMBD, Q_HC_LR}, UpCase{"qwen4_35b", 2048u, 256u}}) {
    const uint32_t hc_dim = Q_HC * uc.embd;
    std::vector<uint16_t> hW((size_t)hc_dim * uc.hc_lr), hLrb((size_t)STEP_MAX_ROWS * uc.hc_lr);
    std::vector<float> hN((size_t)STEP_MAX_ROWS * hc_dim);
    for (auto &v : hW) v = test::to_bf16(normal(rng) * 0.05f);
    for (auto &v : hLrb) v = test::to_bf16(normal(rng));
    for (auto &v : hN) v = normal(rng);
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, hW.size() * 2));
    auto *dLrb = static_cast<uint16_t *>(rt.alloc_device(card, hLrb.size() * 2));
    auto *dN = static_cast<float *>(rt.alloc_device(card, hN.size() * 4));
    auto *dX = static_cast<float *>(rt.alloc_host((size_t)STEP_MAX_ROWS * uc.embd * 4));
    auto *dXb = static_cast<uint16_t *>(rt.alloc_host((size_t)STEP_MAX_ROWS * uc.embd * 2));
    auto *dXa = static_cast<uint8_t *>(rt.alloc_host((size_t)STEP_MAX_ROWS * (uc.embd + uc.embd / 8)));
    L.copy(dW, hW.data(), hW.size() * 2);
    L.copy(dLrb, hLrb.data(), hLrb.size() * 2);
    L.copy(dN, hN.data(), hN.size() * 4);
    L.synchronize();
    const auto up = kernel_layout::select_hc_up_mix(lib.arch(card));
    for (uint32_t ntok : {1u, 6u, 8u, 12u}) {
      plan->nrows = ntok;
      std::fill_n(dX, (size_t)STEP_MAX_ROWS * uc.embd, NAN);
      std::fill_n(dXb, (size_t)STEP_MAX_ROWS * uc.embd, 0x7fc0);
      L.launch(lib.get(card, uc.mod, up.entry), {dW, dLrb, dN, plan, dX, dXa, dXb},
               up.groups_x(hc_dim), 1, 1, up.local_x);
      L.synchronize();
      for (uint32_t m = 0; m < ntok; m++) {
        for (uint32_t i = 0; i < uc.embd; i += 17) {
          double mix = 0.0;
          for (uint32_t s = 0; s < Q_HC; s++) {
            double a = 0.0;
            const uint16_t *wr = hW.data() + ((size_t)i * Q_HC + s) * uc.hc_lr;
            for (uint32_t k = 0; k < uc.hc_lr; k++)
              a += (double)test::from_bf16(wr[k]) * test::from_bf16(hLrb[(size_t)m * uc.hc_lr + k]);
            mix += (double)hN[(size_t)m * hc_dim + (size_t)s * uc.embd + i] / (1.0 + std::exp(-a));
          }
          mix /= (double)Q_HC;
          const size_t idx = (size_t)m * uc.embd + i;
          EXPECT(std::abs(dX[idx] - mix) <= 1e-4 * std::max(1.0, std::abs(mix)),
                 "%s %s T=%u i=%u err %g", uc.mod, up.entry, ntok, i, std::abs(dX[idx] - mix));
          EXPECT(dXb[idx] == test::to_bf16(dX[idx]), "%s %s xb mismatch", uc.mod, up.entry);
        }
      }
    }
    rt.free(dXa);
    rt.free(dXb);
    rt.free(dX);
    rt.free(dN);
    rt.free(dLrb);
    rt.free(dW);
  }
  rt.free(plan);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;
  check_stream(rt, lib, L, card);
  check_cache(rt, lib, L, card);
  check_combine(rt, lib, L, card);
  check_matvec_bf16(rt, lib, L, card);
  if (lib.arch(card).prefer_simd16_bf16_mv) check_hpg_bf16(rt, lib, L, card);

  // Every hidden row has one nonzero coordinate at its own index. The source map reverses all 16.
  {
    constexpr uint32_t H = Q_HC_DIM, W = STEP_MAX_ROWS;
    auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
    auto *hidden = static_cast<float *>(rt.alloc_host((size_t)W * H * sizeof(float)));
    auto *scale = static_cast<float *>(rt.alloc_host(H * sizeof(float)));
    auto *out = static_cast<float *>(rt.alloc_host((size_t)W * H * sizeof(float)));
    std::fill_n(hidden, (size_t)W * H, 0.0f);
    std::fill_n(scale, H, 1.0f);
    std::fill_n(out, (size_t)W * H, NAN);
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
    const double norm = 1.0 / std::sqrt(1.0 / H + Q_EPS);
    for (uint32_t r = 0; r < W; r++)
      for (uint32_t i = 0; i < H; i++) {
        const double want = i == W - 1 - r ? norm : 0;
        EXPECT(std::abs(out[(size_t)r * H + i] - want) <= 1e-5 * norm, "wrong MTP norm at row %u i=%u", r, i);
      }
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
    for (auto &w : W) w = test::to_bf16(normal(rng) * 0.05f);
    for (auto &x : X) x = test::to_bf16(normal(rng));
    const size_t size = (size_t)STEP_MAX_ROWS * N;
    std::vector<double> ref(size);
    double big = 0, worst = 0;
    for (size_t i = 0; i < size; ++i) {
      for (uint32_t k = 0; k < K; ++k)
        ref[i] += (double)test::from_bf16(W[i % N * K + k]) * test::from_bf16(X[i / N * K + k]);
      big = std::max(big, std::abs(ref[i]));
    }

    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
    auto *ntok = static_cast<uint32_t *>(rt.alloc_host(2 * sizeof(uint32_t)));
    auto *y = static_cast<float *>(rt.alloc_host((size + N) * sizeof(float)));
    auto *peer = static_cast<float *>(rt.alloc_host((size + N) * sizeof(float)));
    auto *yb = static_cast<uint16_t *>(rt.alloc_host((size + N) * sizeof(uint16_t)));
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dX, X.data(), X.size() * 2);
    L.synchronize();
    for (uint32_t ks : {1u, 2u, 4u, 8u, 16u}) {
      // The compact kernel starts its DPAS blocks separately on Xe-HPG. Compare like with like.
      std::vector<float> full, compact_full;
      auto run = [&](const char *module, uint32_t n, bool compact, uint32_t tiles = 1) {
        ntok[0] = tiles == 1 ? n : STEP_NARROW_ROWS;
        ntok[1] = n - ntok[0];
        std::fill_n(y, size + N, NAN);
        if (compact) std::fill_n(peer, size + N, NAN);
        std::fill_n(yb, size + N, 0x7fc0);
        const auto kernel = lib.get(card, module, compact ? "mv_xmx_bf16_ks" : "mv_xmx_bf16");
        if (compact)
          L.launch(kernel, {dW, N, K, K, dX, ntok, y, N, 0u, 1.f, ks, yb, N, peer}, (N + 15) / 16, 1, 1, 16 * ks);
        else
          L.launch(kernel, {dW, N, K, K, dX, ntok, y, N, 0u, 1.f, N, ks, yb}, (N + 15) / 16, tiles, 1, 16 * ks);
        L.synchronize();
        for (size_t i = 0; i < n * N; ++i) {
          EXPECT(std::isfinite(y[i]) && yb[i] == test::to_bf16(y[i]), "missing or misrounded output at %zu", i);
          worst = std::max(worst, std::abs(ref[i] - y[i]));
        }
        for (size_t i = n * N; i < size + N; ++i)
          EXPECT(std::isnan(y[i]) && (!compact || std::isnan(peer[i])) && yb[i] == 0x7fc0,
                 "wrote past %u rows at %zu", n, i);
        const auto bytes = size_t(n) * N * sizeof(float);
        if (compact) EXPECT(!std::memcmp(y, peer, bytes), "second destination differs at %u rows", n);
        auto &prefix = compact ? compact_full : full;
        if (prefix.empty())
          prefix.assign(y, y + n * N);
        else
          EXPECT(!std::memcmp(prefix.data(), y, bytes), "%s compact=%d split=%u rows=%u", module, compact, ks, n);
      };
      for (uint32_t n = STEP_MAX_ROWS; n > 0; --n) {
        run("common", n, false);
        run("common_r8", n, false, n > STEP_NARROW_ROWS ? 2u : 1u);
        if (n <= STEP_NARROW_ROWS && ks <= 8) run("common_r8", n, true);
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
