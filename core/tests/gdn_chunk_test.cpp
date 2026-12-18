// Flash Next prompt DeltaNet against an FP64 reference. Packing or splitting a run must preserve its output and state.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

static double abs_error(double got, double want, const char *tensor, size_t i) {
  const double error = std::abs(got - want);
  EXPECT(std::isfinite(error), "%s[%zu]: got %g, expected %g", tensor, i, got, want);
  return error;
}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);

  ze_kernel_handle_t k_conv = lib.get(0, "qwen4exp_prompt", "p_gdn_conv");
  ze_kernel_handle_t k_norm = lib.get(0, "qwen4exp_prompt", "p_gdn_l2norm");
  ze_kernel_handle_t k_recur = lib.get(0, "qwen4exp_gdn", "p_gdn_recur");
  ze_kernel_handle_t k_out = lib.get(0, "qwen4exp_prompt", "p_gdn_out");

  // Packed runs have unaligned starts, decay resets and three value heads per key head.
  {
    constexpr uint32_t D = Q_GDN_D, keys = 2, heads = 6, nch = (2 * keys + heads) * D;
    constexpr uint32_t rows = 208, slots = 5;
    constexpr uint64_t stride = heads * D * D + 16, conv_stride = Q_GDN_HIST * nch;
    auto floats = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
    auto halfs = [&](size_t n) { return static_cast<uint16_t *>(rt.alloc_host(n * sizeof(uint16_t))); };
    float *m = floats(rows * nch), *w_conv = floats(nch * Q_GDN_CONV), *conv_st = floats(slots * conv_stride);
    float *gb = floats(rows * 2 * heads), *norm = floats(D);
    float *state = floats(slots * stride);
    float *u = floats(rows * nch), *z = floats(rows * heads * D), *raw = floats(rows * heads * D);
    uint16_t *o16 = halfs(rows * heads * D);
    auto *plan = static_cast<PromptPlan *>(rt.alloc_host((1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan)));
    auto *runs = plan + 1;

    auto launch = [&](uint32_t count) {
      *plan = {};
      for (uint32_t i = 0; i < count; i++) plan->n += runs[i].n;
      list.launch(k_conv, {m, w_conv, conv_st, conv_stride, nch, runs, u}, (nch + 63) / 64, rows, 1, 64);
      list.launch(k_norm, {u, nch, plan}, 2 * keys, rows, 1, D);
      list.launch(k_recur, {u, nch, gb, state, stride, keys, heads, runs, raw}, heads * 8, 1, count, 64);
      list.launch(k_out, {raw, z, norm, heads, plan, o16}, heads, rows, 1, D);
      list.synchronize();
    };

    std::mt19937 rng(7301);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (uint32_t i = 0; i < rows * nch; i++) m[i] = random(rng);
    for (uint32_t i = 0; i < nch * Q_GDN_CONV; i++) w_conv[i] = 0.5f * random(rng);
    for (uint32_t i = 0; i < slots * conv_stride; i++) conv_st[i] = random(rng);
    for (uint32_t i = 0; i < rows * heads * D; i++) z[i] = random(rng);
    for (uint32_t d = 0; d < D; d++) norm[d] = 0.5f + 0.5f * random(rng);
    for (uint32_t t = 0; t < rows; t++) {
      for (uint32_t h = 0; h < heads; h++) {
        gb[t * 2 * heads + h] = t % 73 == 41 ? -120.0f : -0.03f * (1 + random(rng));
        gb[t * 2 * heads + heads + h] = (1 + random(rng)) * 0.5f;
      }
    }
    for (uint32_t i = 0; i < slots * stride; i++) state[i] = random(rng);
    std::vector<double> ref(state, state + slots * stride);

    auto check = [&](const char *label) {
      std::fill_n(o16, rows * heads * D, (uint16_t)0x7e00);
      std::vector<double> u_ref((size_t)rows * nch, 0.0), out(rows * heads * D, 0.0);
      std::vector<bool> active(rows, false);
      for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
        const auto &p = runs[r];
        for (uint32_t lt = 0; lt < p.n; lt++) {
          const uint32_t t = p.row0 + lt, pos = p.pos0 + lt;
          active[t] = true;
          for (uint32_t h = 0; h < 2 * keys + heads; h++) {
            double ss_u = 0.0;
            for (uint32_t d = 0; d < D; d++) {
              const uint32_t ch = h * D + d;
              double acc = 0.0;
              for (uint32_t j = 0; j < Q_GDN_CONV; j++) {
                const uint32_t back = Q_GDN_HIST - j;
                double mv = lt >= back ? m[(size_t)(t - back) * nch + ch]
                                       : conv_st[(size_t)p.slot * conv_stride +
                                                 ((pos + Q_GDN_HIST - back) % Q_GDN_HIST) * nch + ch];
                acc += w_conv[ch * Q_GDN_CONV + j] * mv;
              }
              double val = acc / (1.0 + std::exp(-acc));
              u_ref[(size_t)t * nch + ch] = val;
              ss_u += val * val;
            }
            if (h < 2 * keys) {
              double inv_u = 1.0 / std::sqrt(ss_u + Q_EPS);
              for (uint32_t d = 0; d < D; d++) u_ref[(size_t)t * nch + h * D + d] *= inv_u;
            }
          }
          for (uint32_t h = 0; h < heads; h++) {
            const double *q = u_ref.data() + (size_t)t * nch + (h % keys) * D, *k = q + keys * D;
            double decay = std::exp((double)gb[t * 2 * heads + h]), beta = gb[t * 2 * heads + heads + h];
            double raw_row[D], ss = 0.0;
            for (uint32_t c = 0; c < D; c++) {
              double *s = ref.data() + p.slot * stride + (h * D + c) * D;
              double sk = 0, sq = 0;
              for (uint32_t d = 0; d < D; d++) sk += s[d] * k[d];
              double delta = beta * (u_ref[(size_t)t * nch + (2 * keys + h) * D + c] - decay * sk);
              for (uint32_t d = 0; d < D; d++) {
                s[d] = decay * s[d] + k[d] * delta;
                sq += q[d] * s[d];
              }
              raw_row[c] = sq / std::sqrt((double)D);
              ss += raw_row[c] * raw_row[c];
            }
            double inv = 1.0 / std::sqrt(ss / (double)D + Q_EPS);
            for (uint32_t c = 0; c < D; c++) {
              double zf = z[(t * heads + h) * D + c];
              double sig = 1.0 / (1.0 + std::exp(-zf));
              out[(t * heads + h) * D + c] = raw_row[c] * inv * norm[c] * sig;
            }
          }
        }
      }
      launch(PROMPT_MAX_RUNS);
      double max_out = 0.0, max_state = 0.0;
      for (uint32_t t = 0; t < rows; t++) {
        if (!active[t]) {
          for (uint32_t i = 0; i < heads * D; i++)
            EXPECT(o16[t * heads * D + i] == 0x7e00, "%s: write to inactive row %u", label, t);
          continue;
        }
        for (uint32_t i = 0; i < heads * D; i++) {
          size_t idx = (size_t)t * heads * D + i;
          max_out = std::max(max_out, abs_error(ggml_fp16_to_fp32(o16[idx]), out[idx], "o16", idx));
        }
      }
      for (size_t i = 0; i < ref.size(); i++) max_state = std::max(max_state, abs_error(state[i], ref[i], "state", i));
      EXPECT(max_out < 2e-3 && max_state < 1e-5, "%s: max_o16=%.3e max_state=%.3e", label, max_out, max_state);
    };

    runs[0] = {127, 32, 3, 0};
    runs[1] = {65, 8, 2, 127};
    runs[2] = {1, 0, 1, 192};
    runs[3] = {};
    check("multi_run_1");
    runs[0] = {64, 73, 2, 0};
    runs[1] = {129, 159, 3, 64};
    runs[2] = {7, 1, 1, 193};
    runs[3] = {};
    const auto run = runs[1];
    float *slot = state + run.slot * stride;
    std::vector<float> initial(slot, slot + stride);
    check("multi_run_2");

    // Replay the middle run alone with the same starting state and convolution history.
    const size_t offset = (size_t)run.row0 * heads * D, size = (size_t)run.n * heads * D;
    std::vector<uint16_t> packed(o16 + offset, o16 + offset + size);
    std::vector<float> packed_state(slot, slot + stride);
    std::memmove(m, m + run.row0 * nch, run.n * nch * sizeof(float));
    std::memmove(gb, gb + run.row0 * 2 * heads, run.n * 2 * heads * sizeof(float));
    std::memmove(z, z + offset, size * sizeof(float));
    std::copy(initial.begin(), initial.end(), slot);
    std::fill_n(o16, size, (uint16_t)0x7e00);
    std::fill_n(runs, PROMPT_MAX_RUNS, PromptPlan{});
    runs[0] = {run.n, run.pos0, run.slot, 0};
    launch(1);
    EXPECT(std::memcmp(o16, packed.data(), size * sizeof(uint16_t)) == 0, "alone_vs_packed: o16 differs");
    EXPECT(std::memcmp(slot, packed_state.data(), stride * sizeof(float)) == 0, "alone_vs_packed: state differs");

    for (void *p : {(void *)plan, (void *)o16, (void *)raw, (void *)state, (void *)norm, (void *)z, (void *)u,
                    (void *)gb, (void *)conv_st, (void *)w_conv, (void *)m})
      rt.free(p);
  }

  // Carry the state from a short prefix into a long run without changing the recurrence.
  {
    constexpr uint32_t T = 4095, D = Q_GDN_D, nkh = 8, nvh = 24, nch = (2 * nkh + nvh) * D;
    constexpr uint32_t split = 255;
    constexpr uint64_t S_elems = (uint64_t)nvh * D * D;
    float *d_u = static_cast<float *>(rt.alloc_device(0, (size_t)T * nch * 4));
    float *d_gb = static_cast<float *>(rt.alloc_device(0, (size_t)T * 2 * nvh * 4));
    float *d_z = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    float *d_norm = static_cast<float *>(rt.alloc_device(0, D * 4));
    float *d_S_ref = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_S_split = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_raw_ref = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    float *d_raw_split = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    uint16_t *d_o16_ref = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    uint16_t *d_o16_split = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));
    runs[0] = {T, 0, 0, 0};
    runs[1] = {split, 0, 0, 0};
    runs[2] = {T - split, split, 0, split};

    std::vector<float> h_u((size_t)T * nch), h_gb((size_t)T * 2 * nvh), h_S(S_elems);
    std::vector<float> h_z((size_t)T * nvh * D), h_norm(D);
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float &x : h_u) x = random(rng);
    for (float &x : h_z) x = random(rng);
    for (float &x : h_norm) x = 0.5f + 0.5f * random(rng);
    for (uint32_t t = 0; t < T; t++) {
      for (uint32_t h = 0; h < 2 * nkh; h++) {
        float *v = h_u.data() + (size_t)t * nch + h * D;
        double ss = 0;
        for (uint32_t d = 0; d < D; d++) ss += (double)v[d] * v[d];
        for (uint32_t d = 0; d < D; d++) v[d] /= std::sqrt(ss);
      }
      for (uint32_t h = 0; h < nvh; h++) {
        h_gb[(size_t)t * 2 * nvh + h] = (t % 500 == 123) ? -120.0f : -0.02f * (1 + random(rng));
        h_gb[(size_t)t * 2 * nvh + nvh + h] = 0.5f * (1 + random(rng));
      }
    }
    for (float &x : h_S) x = 0.05f * random(rng);

    list.copy(d_u, h_u.data(), h_u.size() * 4);
    list.copy(d_gb, h_gb.data(), h_gb.size() * 4);
    list.copy(d_z, h_z.data(), h_z.size() * 4);
    list.copy(d_norm, h_norm.data(), h_norm.size() * 4);
    list.copy(d_S_ref, h_S.data(), h_S.size() * 4);
    list.copy(d_S_split, h_S.data(), h_S.size() * 4);
    list.barrier();
    list.launch(k_recur, {d_u, nch, d_gb, d_S_ref, S_elems, nkh, nvh, runs, d_raw_ref}, nvh * 8, 1, 1, 64);
    list.launch(k_out, {d_raw_ref, d_z, d_norm, nvh, runs, d_o16_ref}, nvh, T, 1, D);
    for (uint32_t i : {1u, 2u})
      list.launch(k_recur, {d_u, nch, d_gb, d_S_split, S_elems, nkh, nvh, runs + i, d_raw_split}, nvh * 8, 1, 1, 64);
    list.launch(k_out, {d_raw_split, d_z, d_norm, nvh, runs, d_o16_split}, nvh, T, 1, D);
    list.synchronize();

    std::vector<uint16_t> o16_ref((size_t)T * nvh * D), o16_split((size_t)T * nvh * D);
    std::vector<float> s_ref(S_elems), s_split(S_elems);
    list.copy(o16_ref.data(), d_o16_ref, o16_ref.size() * 2);
    list.copy(o16_split.data(), d_o16_split, o16_split.size() * 2);
    list.copy(s_ref.data(), d_S_ref, s_ref.size() * 4);
    list.copy(s_split.data(), d_S_split, s_split.size() * 4);
    list.synchronize();

    EXPECT(o16_split == o16_ref, "splitting the prompt changed the output");
    EXPECT(s_split == s_ref, "splitting the prompt changed the final state");

    for (void *p : {(void *)runs, (void *)d_u, (void *)d_gb, (void *)d_z,
                    (void *)d_norm, (void *)d_S_ref, (void *)d_S_split, (void *)d_raw_ref, (void *)d_raw_split,
                    (void *)d_o16_ref, (void *)d_o16_split})
      rt.free(p);
  }
  return 0;
}
