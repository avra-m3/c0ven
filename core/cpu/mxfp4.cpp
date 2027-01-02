#include "mxfp4.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MX_TARGET __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")))
#endif

namespace engine {
namespace {

using std::size_t;

constexpr int8_t kTwice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Halve E8M0 to compensate for doubled E2M1. The first two exponents give FP32 subnormals.
inline float half_scale(uint32_t e) {
  return std::bit_cast<float>(e == 255 ? 0x7fc00000u : e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

inline float activation_scale(const uint8_t *p) {
  float d;
  std::memcpy(&d, p + 32, sizeof(d));
  return d;
}

#ifdef MX_TARGET
const bool kAvx2 = __builtin_cpu_supports("avx2");
const bool kVector = kAvx2 && __builtin_cpu_supports("fma") &&
                     __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                     __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
                     __builtin_cpu_supports("avx512vnni");

[[gnu::target("avx2")]] void quantize_vector(const float *x, uint8_t *dst, uint32_t k) {
  for (; k; k -= 32, x += 32, dst += 36) {
    __m256 v[4];
    __m256 peak = _mm256_setzero_ps();
    for (int j = 0; j < 4; j++) {
      v[j] = _mm256_loadu_ps(x + 8 * j);
      peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v[j]));
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    const float d = _mm_cvtss_f32(m) / 127.0f;
    std::memcpy(dst + 32, &d, sizeof(d));
    const __m256 inv = _mm256_set1_ps(d ? 1.0f / d : 0.0f);
    for (int j = 0; j < 4; j++) {
      // Compare the fraction directly: adding 0.5 can round a value just below a tie up to it.
      const __m256 y = _mm256_mul_ps(v[j], inv);
      const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), y);
      const __m256 whole = _mm256_floor_ps(mag);
      const __m256 up = _mm256_cmp_ps(_mm256_sub_ps(mag, whole), _mm256_set1_ps(0.5f), _CMP_GE_OQ);
      const __m256i q = _mm256_sub_epi32(_mm256_cvttps_epi32(whole), _mm256_castps_si256(up));
      const __m256i sign = _mm256_or_si256(_mm256_castps_si256(y), _mm256_set1_epi32(1));
      const __m256i signed_q = _mm256_sign_epi32(q, sign);
      const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(signed_q), _mm256_extracti128_si256(signed_q, 1));
      const __m128i bytes = _mm_packs_epi16(words, words);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + 8 * j), bytes);
    }
  }
}

template <size_t R>
MX_TARGET void dot_vector(uint32_t k, const uint8_t *codes, const uint8_t *scales, const void *const *a, float *out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kTwice)));
  const __m256i shifts = _mm256_set1_epi64x(0x1c1814100c080400LL);
  __m256 sum[R] = {};
  for (size_t b = 0; b < k / 32; b++) {
    // Each 64-bit lane holds four packed bytes. VBMI selects eight windows four bits apart.
    // The repeated table ignores the fifth index bit, which belongs to the next code.
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes + 16 * b));
    const __m256i idx = _mm256_multishift_epi64_epi8(shifts, _mm256_cvtepu32_epi64(packed));
    const __m256i w = _mm256_permutexvar_epi8(idx, table);
    const __m256i mag = _mm256_abs_epi8(w);
    const float scale = half_scale(scales[b]);
    for (size_t r = 0; r < R; r++) {
      const auto *p = static_cast<const uint8_t *>(a[r]) + 36 * b;
      // VNNI takes unsigned times signed. Moving the sign is exact because A8 never emits -128.
      const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
      const __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), mag, _mm256_sign_epi8(x, w));
      const __m256 d = _mm256_set1_ps(scale * activation_scale(p));
      sum[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), d, sum[r]);
    }
  }
  for (size_t r = 0; r < R; r++) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(sum[r]), _mm256_extractf128_ps(sum[r], 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    out[r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
  }
}

template <size_t... I>
constexpr auto dots(std::index_sequence<I...>) {
  return std::array{&dot_vector<I + 1>...};
}
#endif

}  // namespace

void mxfp4_quantize(const float *x, void *dst, uint32_t k) {
  auto *p = static_cast<uint8_t *>(dst);
#ifdef MX_TARGET
  if (kAvx2) return quantize_vector(x, p, k);
#endif
  for (; k; k -= 32, x += 32, p += 36) {
    float peak = 0;
    for (int j = 0; j < 32; j++) peak = std::max(peak, std::abs(x[j]));
    const float d = peak / 127.0f;
    const float inv = d ? 1.0f / d : 0.0f;
    for (int j = 0; j < 32; j++) p[j] = static_cast<int8_t>(std::round(x[j] * inv));
    std::memcpy(p + 32, &d, sizeof(d));
  }
}

void mxfp4_dot(uint32_t k, const uint8_t *codes, const uint8_t *scales, const void *const *a, uint32_t count, float *out) {
#ifdef MX_TARGET
  static constexpr auto table = dots(std::make_index_sequence<16>{});
  if (kVector) return table[count - 1](k, codes, scales, a, out);
#endif
  float sum[16] = {};
  for (size_t b = 0; b < k / 32; b++) {
    int8_t w[32];
    for (int j = 0; j < 16; j++) {
      const uint8_t pair = codes[16 * b + j];
      w[2 * j] = kTwice[pair & 15];
      w[2 * j + 1] = kTwice[pair >> 4];
    }
    const float scale = half_scale(scales[b]);
    for (uint32_t r = 0; r < count; r++) {
      const auto *p = static_cast<const uint8_t *>(a[r]) + 36 * b;
      int dot = 0;
      for (int j = 0; j < 32; j++) dot += w[j] * static_cast<int8_t>(p[j]);
      sum[r] += dot * (scale * activation_scale(p));
    }
  }
  std::copy_n(sum, count, out);
}

}  // namespace engine
