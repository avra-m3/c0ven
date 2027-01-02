// Packed rows supply the same codes to float conversion and CPU expert products.
// Keep ggml's lane assignments and scale order for bitwise agreement (core/tests/multirow_test.cpp).
#include "multirow.h"

#include <immintrin.h>

#include <bit>
#include <cstring>
#include <type_traits>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"

namespace engine {

namespace {

// ggml's keven_signs_q2xs: for a 7-bit index i, 8 bytes of +1 or -1, byte j negative when bit j of i is set and
// byte 7 negative when i has an odd number of bits (IQ3_XXS's signs keep an even count per 8 values).
struct EvenSigns {
  uint64_t v[128];
  constexpr EvenSigns() : v() {
    for (unsigned i = 0; i < 128; i++) {
      const unsigned signs = i | ((std::popcount(i) & 1u) << 7);
      for (int j = 0; j < 8; j++)
        v[i] |= uint64_t((signs >> j) & 1 ? 0xff : 1) << (8 * j);
    }
  }
};
constexpr EvenSigns kEvenSigns;

// The dispatchers below also run on baseline x86-64.
#define PACKED [[gnu::target("avx2,fma,f16c")]]

PACKED inline float fp16_to_fp32(ggml_half h) { return _cvtsh_ss(h); }

PACKED inline float hsum_float_8(const __m256 x) {
  __m128 res = _mm256_extractf128_ps(x, 1);
  res = _mm_add_ps(res, _mm256_castps256_ps128(x));
  res = _mm_add_ps(res, _mm_movehl_ps(res, res));
  res = _mm_add_ss(res, _mm_movehdup_ps(res));
  return _mm_cvtss_f32(res);
}

// Each group produces eight integer sums. Only the codebook, signs and scale vary by format.
struct Iq32 {
  __m256i magnitude;
  __m256i sign;
  __m256i scale;
};

PACKED inline __m256i signs32(const uint8_t *p) {
  uint32_t word;
  std::memcpy(&word, p, sizeof(word));
  const auto lanes = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
  const auto bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(word), lanes);
  const auto mask = _mm256_set1_epi64x(0x8040201008040201ull);
  // For sign_epi8: ceil(((x & m) + (255 - m)) / 2) is 128 for a set bit, 64..127 otherwise.
  return _mm256_avg_epu8(_mm256_and_si256(bytes, mask), _mm256_xor_si256(mask, _mm256_set1_epi8(-1)));
}

PACKED inline Iq32 decode32(const block_iq2_s &x, int j) {
  const uint8_t *q = x.qs + 4 * j;
  const uint32_t h = x.qh[j];
  auto at = [&](int k) { return iq2s_grid[q[k] | ((h << (8 - 2 * k)) & 0x300)]; };
  const auto v = _mm256_set_epi64x(at(3), at(2), at(1), at(0));
  // One scale byte per group. Its low and high nibbles belong to the two halves of the vector.
  uint64_t a;
  std::memcpy(&a, x.scales, sizeof(a));
  const auto nibbles = _mm_and_si128(_mm_set_epi64x(a >> 4, a), _mm_set1_epi8(15));
  const auto scales = _mm256_cvtepi8_epi16(_mm_add_epi8(_mm_slli_epi16(nibbles, 1), _mm_set1_epi8(1)));
  return {v, signs32(x.qs + QK_K / 8 + 4 * j), _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + 0x0202 * j))};
}

PACKED inline Iq32 decode32(const block_iq3_xxs &x, int j) {
  const uint8_t *q = x.qs + 8 * j;
  const auto v = _mm256_set_epi32(iq3xxs_grid[q[7]], iq3xxs_grid[q[6]], iq3xxs_grid[q[5]], iq3xxs_grid[q[4]],
                                  iq3xxs_grid[q[3]], iq3xxs_grid[q[2]], iq3xxs_grid[q[1]], iq3xxs_grid[q[0]]);
  uint32_t bits;
  std::memcpy(&bits, x.qs + QK_K / 4 + 4 * j, sizeof(bits));
  auto signs = [&](int k) { return kEvenSigns.v[(bits >> (7 * k)) & 127]; };
  return {v, _mm256_set_epi64x(signs(3), signs(2), signs(1), signs(0)), _mm256_set1_epi16(2 * (bits >> 28) + 1)};
}

PACKED inline Iq32 decode32(const block_iq3_s &x, int j) {
  const uint8_t *q = x.qs + 8 * j;
  const uint32_t h = x.qh[j];
  auto at = [&](int k) { return iq3s_grid[q[k] | ((h << (8 - k)) & 0x100)]; };
  const auto v = _mm256_set_epi32(at(7), at(6), at(5), at(4), at(3), at(2), at(1), at(0));
  const uint32_t scale = x.scales[j / 2] >> (4 * (j & 1));
  return {v, signs32(x.signs + 4 * j), _mm256_set1_epi16(2 * (scale & 15) + 1)};
}

PACKED inline __m256i iq4_values(const uint8_t *p) {
  // The two lanes of the shuffle take the low and high nibbles of the same 16 bytes.
  const auto grid = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
  const auto bytes = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)p));
  const auto indices = _mm256_srlv_epi32(bytes, _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4));
  return _mm256_shuffle_epi8(grid, _mm256_and_si256(indices, _mm256_set1_epi8(15)));
}

inline int iq4_scale(const block_iq4_xs &x, int j) {
  const int lo = (x.scales_l[j / 2] >> (4 * (j % 2))) & 15;
  const int hi = (x.scales_h >> (2 * j)) & 3;
  return lo + 16 * hi - 32;
}

PACKED inline Iq32 decode32(const block_iq4_xs &x, int j) {
  const auto v = iq4_values(x.qs + 16 * j);
  return {_mm256_abs_epi8(v), v, _mm256_set1_epi16(iq4_scale(x, j))};
}

PACKED inline void expand16(__m128i codes, __m256 scale, float *out) {
  const auto lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
  const auto hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(codes, 8)));
  _mm256_storeu_ps(out, _mm256_mul_ps(scale, lo));
  _mm256_storeu_ps(out + 8, _mm256_mul_ps(scale, hi));
}

template <class Block>
PACKED void expand_row(const void *src, float *out, int64_t n) {
  constexpr int groups = std::is_same_v<Block, block_iq4_xs> ? QK_K / 32 : 1;
  const auto *x = static_cast<const Block *>(src);
  for (int64_t i = 0; i < n; i += 32 * groups, ++x) {
    const float d = fp16_to_fp32(x->d);
    for (int j = 0; j < groups; ++j) {
      __m256i codes;
      if constexpr (std::is_same_v<Block, block_q8_0>)
        codes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x->qs));
      else
        codes = iq4_values(x->qs + 16 * j);
      float scale = d;
      if constexpr (std::is_same_v<Block, block_iq4_xs>) scale *= iq4_scale(*x, j);
      const auto s = _mm256_set1_ps(scale);
      expand16(_mm256_castsi256_si128(codes), s, out + i + 32 * j);
      expand16(_mm256_extracti128_si256(codes, 1), s, out + i + 32 * j + 16);
    }
  }
}

template <class Block, int R, int Divisor>
PACKED void iq_dot(int n, const void *vx, const void *const *vy, float *s) {
  const auto *x = static_cast<const Block *>(vx);
  const block_q8_K *y[R];
  for (int r = 0; r < R; ++r) y[r] = static_cast<const block_q8_K *>(vy[r]);
  __m256 acc[R] = {};
  for (int i = 0; i < n / QK_K; ++i) {
    __m256i sum[R] = {};
    // Independent codebook reads can overlap. The floating-point sum still advances one block at a time.
#pragma GCC unroll 8
    for (int j = 0; j < QK_K / 32; ++j) {
      const auto t = decode32(x[i], j);
      for (int r = 0; r < R; ++r) {
        const auto a = _mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32 * j));
        const auto pairs = _mm256_maddubs_epi16(t.magnitude, _mm256_sign_epi8(a, t.sign));
        sum[r] = _mm256_add_epi32(sum[r], _mm256_madd_epi16(pairs, t.scale));
      }
    }
    const float dx = fp16_to_fp32(x[i].d);
    for (int r = 0; r < R; ++r) {
      const auto scale = _mm256_set1_ps(dx * y[r][i].d);
      acc[r] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum[r]), acc[r]);
    }
  }
  for (int r = 0; r < R; ++r) s[r] = hsum_float_8(acc[r]) / Divisor;
}

PACKED inline __m256 add_iq4(__m256 sum, __m256i w, float d, const block_q8_0 &x) {
  const auto a = _mm256_loadu_si256((const __m256i *)x.qs);
  const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
  const auto dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
  const auto scale = _mm256_set1_ps(fp16_to_fp32(x.d) * d);
  return _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), sum);
}

template <int R>
PACKED void iq4_nl(int n, const void *vx, const void *const *vy, float *s) {
  const auto *x = static_cast<const block_iq4_nl *>(vx);
  const block_q8_0 *y[R];
  for (int r = 0; r < R; ++r) y[r] = static_cast<const block_q8_0 *>(vy[r]);
  // ggml adds a final unpaired block after reducing both vectors, with scalar rounding.
  if ((n / QK4_NL) % 2) {
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ4_NL)->vec_dot;
    for (int r = 0; r < R; ++r) dot(n, s + r, 0, vx, 0, vy[r], 0, 1);
    return;
  }
  // The reference keeps even and odd blocks in separate sums until the end.
  __m256 even[R] = {}, odd[R] = {};
  for (int i = 0; i + 1 < n / QK4_NL; i += 2) {
    const auto a = iq4_values(x[i].qs), b = iq4_values(x[i + 1].qs);
    const auto da = fp16_to_fp32(x[i].d), db = fp16_to_fp32(x[i + 1].d);
    for (int r = 0; r < R; ++r) {
      even[r] = add_iq4(even[r], a, da, y[r][i]);
      odd[r] = add_iq4(odd[r], b, db, y[r][i + 1]);
    }
  }
  for (int r = 0; r < R; ++r) s[r] = hsum_float_8(_mm256_add_ps(even[r], odd[r]));
}

// Two Q8_0 scales per Q2_0 block. Keep the two integer dots in alternate dwords until both are complete.
template <int R>
PACKED void q2_0(int n, const void *vx, const void *const *vy, float *s) {
  const auto *x = static_cast<const block_q2_0 *>(vx);
  const block_q8_0 *y[R];
  for (int r = 0; r < R; ++r) y[r] = static_cast<const block_q8_0 *>(vy[r]);
  const auto shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
  const auto order = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
  float sum[R] = {};
  for (int i = 0; i < n / QK2_0; ++i) {
    const float dx = fp16_to_fp32(x[i].d);
    const auto bits = _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)x[i].qs));
    __m256i q[2];
    for (int k = 0; k < 2; ++k) {
      // Byte b after a shift of 2s contains code 4b + s. Transpose the four shifts back into code order.
      const int l = 2 * k, h = l + 1;
      const auto words = _mm256_permutevar8x32_epi32(bits, _mm256_setr_epi32(l, l, l, l, h, h, h, h));
      const auto codes = _mm256_and_si256(_mm256_srlv_epi32(words, shifts), _mm256_set1_epi8(3));
      q[k] = _mm256_sub_epi8(_mm256_shuffle_epi8(codes, order), _mm256_set1_epi8(1));
    }
    for (int r = 0; r < R; ++r) {
      const block_q8_0 *b = y[r] + 2 * i;
      __m256i pairs[2];
      for (int k = 0; k < 2; ++k) {
        const auto a = _mm256_loadu_si256((const __m256i *)b[k].qs);
        pairs[k] = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(q[k], a));
      }
      // Even a full dot is bounded by 32 * 128 * 2. Each product with its FP16 scale is exact in FP32.
      const auto t = _mm256_add_epi16(_mm256_unpacklo_epi32(pairs[0], pairs[1]), _mm256_unpackhi_epi32(pairs[0], pairs[1]));
      const auto v = _mm_add_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
      const auto w = _mm_madd_epi16(v, _mm_set1_epi16(1));
      const auto dots = _mm_add_epi32(w, _mm_unpackhi_epi64(w, w));
      const auto scales = _mm_cvtph_ps(_mm_setr_epi16(b[0].d, b[1].d, 0, 0, 0, 0, 0, 0));
      const auto scaled = _mm_mul_ps(scales, _mm_cvtepi32_ps(dots));
      sum[r] += dx * _mm_cvtss_f32(_mm_add_ss(scaled, _mm_movehdup_ps(scaled)));
    }
  }
  for (int r = 0; r < R; ++r) s[r] = sum[r];
}

#undef PACKED

// Rows in groups of up to 4: past 4 the accumulators no longer fit the registers.
template <void (*F1)(int, const void *, const void *const *, float *), void (*F2)(int, const void *, const void *const *, float *),
          void (*F3)(int, const void *, const void *const *, float *), void (*F4)(int, const void *, const void *const *, float *)>
void rows(int n, const void *x, const void *const *y, int R, float *s) {
  for (; R >= 4; R -= 4, y += 4, s += 4) F4(n, x, y, s);
  if (R == 3) F3(n, x, y, s);
  if (R == 2) F2(n, x, y, s);
  if (R == 1) F1(n, x, y, s);
}

template <class Block, int Divisor>
constexpr DotRows iq_rows =
    rows<iq_dot<Block, 1, Divisor>, iq_dot<Block, 2, Divisor>, iq_dot<Block, 3, Divisor>, iq_dot<Block, 4, Divisor>>;

// ggml_cpu_has_* reports build flags, not the CPU running this code.
bool packed_rows() {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

}  // namespace

RowDecoder row_decoder_for(uint32_t type) {
  if (packed_rows()) {
    switch ((ggml_type)type) {
      case GGML_TYPE_IQ4_NL: return expand_row<block_iq4_nl>;
      case GGML_TYPE_IQ4_XS: return expand_row<block_iq4_xs>;
      case GGML_TYPE_Q8_0: return expand_row<block_q8_0>;
      default: break;
    }
  }
  return ggml_get_type_traits((ggml_type)type)->to_float;
}

DotRows dot_rows_for(uint32_t type) {
  // A generic ggml build sums in a different order even on a host with AVX2.
  if (!packed_rows() || !ggml_cpu_has_avx2()) return nullptr;
  switch ((ggml_type)type) {
    case GGML_TYPE_IQ2_S: return iq_rows<block_iq2_s, 8>;
    case GGML_TYPE_IQ3_XXS: return iq_rows<block_iq3_xxs, 4>;
    case GGML_TYPE_IQ3_S: return iq_rows<block_iq3_s, 1>;
    case GGML_TYPE_IQ4_XS: return iq_rows<block_iq4_xs, 1>;
    case GGML_TYPE_IQ4_NL: return rows<iq4_nl<1>, iq4_nl<2>, iq4_nl<3>, iq4_nl<4>>;
    case GGML_TYPE_Q2_0: return rows<q2_0<1>, q2_0<2>, q2_0<3>, q2_0<4>>;
    default: return nullptr;
  }
}

}  // namespace engine
