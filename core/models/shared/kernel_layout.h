// Pure value-struct kernel layout descriptors and selectors driven by ze::ArchProfile (ADR-0125).
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cpu/experts.h"
#include "load/gguf.h"
#include "models/shared/banks.h"
#include "models/shared/quant_ops.h"
#include "moe_tile.h"
#include "quant.h"
#include "step.h"
#include "step/width.h"
#include "ze/arch.h"

namespace engine::kernel_layout {

// Each expert may have a partial final tile. Assignment indices and tile counts are u32 in the kernels.
inline uint32_t route_tiles(uint32_t rows, uint32_t used, uint32_t experts) {
  const uint64_t jobs = uint64_t(rows) * used;
  const uint64_t tiles = (jobs + MOE_TILE - 1) / MOE_TILE + experts;
  if (jobs > UINT32_MAX || tiles > UINT32_MAX) throw std::invalid_argument("expert assignment table overflow");
  return uint32_t(tiles);
}

struct RouteCapacity {
  uint32_t experts;  // zero for a router with a dynamic-width fallback
  uint32_t used, step_rows;
  uint32_t packet_ids, packet_inputs;  // elements per row
  uint32_t group_threads;  // zero without the grouped decode kernel
  ExpertOutput output;

  void check(const shared::ExpertBank &b, const ExpertProduct &product, uint32_t prompt_rows) const {
    if (!used || b.used != used || b.experts < used || (experts && b.experts != experts) ||
        used > MOE_GROUP_WG(1) || used > packet_ids || b.inputs > packet_inputs ||
        (step_rows != STEP_NARROW_ROWS && step_rows != STEP_MAX_ROWS) ||
        (group_threads && group_threads != MOE_GROUP_WG(step_rows)))
      throw std::invalid_argument("expert routes do not fit the compiled step or miss packet");
    if (product.inputs != b.inputs || product.hidden != b.hidden || product.outputs != b.outputs ||
        product.output != output)
      throw std::invalid_argument("expert product does not match the router");
    route_tiles(prompt_rows, used, b.experts);
  }
};

struct GemmLayout {
  std::string module;
  const char *kernel = "gemm";
  uint32_t tile_n = 128;
  uint32_t tile_t = 64;
  uint32_t local_x = 64;
  uint32_t band = 0;

  uint32_t groups_n(uint32_t n) const { return (n + tile_n - 1) / tile_n; }
  uint32_t groups_t(uint32_t rows) const { return (rows + tile_t - 1) / tile_t; }
};

inline GemmLayout select_gemm(const ze::ArchProfile &arch, bool bf16, uint32_t n, uint32_t k,
                              uint32_t tm = 8, uint32_t tn = 2, uint32_t sg = 4) {
  GemmLayout g;
  g.module = bf16 ? "gemm_bf16" : "gemm_f16";
  if (tm != 8 || tn != 2) g.module += "_t" + std::to_string(tm) + "n" + std::to_string(tn);
  if (sg != 4) g.module += "s" + std::to_string(sg);
  g.tile_n = arch.vector_sg * tn * sg;
  g.tile_t = 8 * tm;
  g.local_x = arch.vector_sg * sg;
  const uint64_t bytes = static_cast<uint64_t>(n) * k * 2;
  g.band = bytes > (18u << 20) ? 4u : 0u;
  return g;
}

inline GemmLayout select_nano_gemm(const ze::ArchProfile &arch, uint32_t n, uint32_t k, uint32_t rows) {
  const bool small_n = n <= 128;
  const bool small_t = rows <= 64;
  const uint32_t tm = (small_n || small_t) ? 4u : 8u;
  const uint32_t tn = small_n ? 1u : 2u;
  GemmLayout g = select_gemm(arch, true, n, k, tm, tn);
  g.band = (!small_n && !small_t && n >= 512 && rows >= 128) ? 4u : 0u;
  return g;
}

struct PackedGemmLayout {
  uint64_t weight_bytes = 0;
  uint32_t capacity = 0;
  uint32_t band = 0;

  bool enabled() const { return capacity > 0; }
};

inline PackedGemmLayout select_packed_gemm(const ze::ArchProfile &arch, bool dense_quant, uint32_t n, uint32_t k,
                                           uint32_t rows, uint64_t scratch_bytes, uint32_t mode = 0) {
  PackedGemmLayout out;
  if (!arch.prefer_packed_gemm || mode != 0u || rows < 128u || n < 128u || (k % 32u) != 0u ||
      (dense_quant && (n % 8u) != 0u))
    return out;
  const uint64_t wb =
      dense_quant ? 0ull : ((static_cast<uint64_t>(n + 7u) & ~7ull) * k * 2ull + 255ull) & ~255ull;
  if (scratch_bytes <= wb) return out;
  const uint64_t fit = (scratch_bytes - wb) / (2ull * k);
  const uint64_t cap = std::min<uint64_t>((fit / 128ull) * 128ull, rows);
  if (cap == 0) return out;
  out.weight_bytes = wb;
  out.capacity = static_cast<uint32_t>(cap);
  out.band = static_cast<uint64_t>(n) * k * 2ull > (12u << 20) ? 4u : 0u;
  return out;
}

struct MvXmxLayout {
  const char *entry = "mv_xmx_bf16";
  uint32_t ksplit = 4;
  uint32_t local_x = 64;
  uint32_t rows_per_wg = 16;

  uint32_t groups_n(uint32_t n) const { return (n + rows_per_wg - 1u) / rows_per_wg; }
};

inline MvXmxLayout select_mv_xmx(const ze::ArchProfile &arch, uint32_t rows, uint32_t k = 0, uint32_t fixed_ks = 0) {
  if (arch.prefer_simd16_bf16_mv && k >= 16u && (k % 16u) == 0u) {
    if (rows <= 1024u) {
      uint32_t ks = (rows < 128u || k >= 8192u) ? 8u : 4u;
      while (ks > 1u && (k % (16u * ks)) != 0u) ks /= 2u;
      return {"mv_bf16_ks_hpg", ks, arch.vector_sg * ks, 1u};
    }
    return {"mv_bf16_hpg", 1u, 64u, 8u};
  }
  const uint32_t ks = fixed_ks ? fixed_ks : (rows < 128u ? 16u : 4u);
  return {"mv_xmx_bf16", ks, arch.vector_sg * ks, 16u};
}

inline MvXmxLayout select_nano_mv_xmx(const ze::ArchProfile &arch, uint32_t k, bool ordered) {
  const uint32_t ks = ordered ? 1u : (k % 128u == 0u ? 8u : 4u);
  return {"mv_xmx_bf16_ks", ks, arch.vector_sg * ks, 16u};
}

struct HcUpMixLayout {
  const char *entry = "hc_up_mix_xmx";
  uint32_t local_x = 128;

  uint32_t groups_x(uint32_t hc_dim) const { return hc_dim / 128u; }
};

inline HcUpMixLayout select_hc_up_mix(const ze::ArchProfile &arch) {
  if (arch.prefer_simd16_bf16_mv) return {"hc_up_mix_hpg", 256u};
  return {"hc_up_mix_xmx", 128u};
}

struct MatvecBf16Layout {
  uint32_t lpr = 16;
  uint32_t local_x = 64;
  uint32_t rows_per_wg = 4;

  uint32_t groups_n(uint32_t rows) const { return (rows + rows_per_wg - 1u) / rows_per_wg; }
};

inline MatvecBf16Layout select_matvec_bf16(const ze::ArchProfile &arch, uint32_t lpr) {
  const uint32_t local_x = arch.prefer_single_sg_matvec_bf16 ? arch.vector_sg : 64u;
  return {lpr, local_x, local_x / lpr};
}

struct QuantMatvecLayout {
  std::string module;
  std::string entry;
  uint32_t lanes = 16;
  uint32_t ksplit = 0;
  uint32_t local_x = 64;
  uint32_t rows_per_wg = 4;

  uint32_t groups_n(uint32_t rows) const { return (rows + rows_per_wg - 1u) / rows_per_wg; }
};

inline QuantMatvecLayout select_quant_matvec(const ze::ArchProfile &arch, uint32_t type, uint32_t k, uint32_t rows,
                                             uint32_t width, uint32_t ks_max_rows = 512) {
  QuantMatvecLayout out;
  out.lanes = model_ops::lanes_for(type, k);
  out.rows_per_wg = arch.vector_sg / out.lanes;
  if (rows <= ks_max_rows && out.lanes == 8) {
    out.ksplit = 4;
    const bool one = arch.prefer_hpg_short_matvec && width == 1 && MATVEC_STEP_MODULE(type, out.lanes);
    out.entry = one ? "matvec_ks_1" : "matvec_ks";
    out.local_x = arch.vector_sg * out.ksplit;
  } else if (MATVEC_STEP_MODULE(type, out.lanes)) {
    // Equal token tiles keep sub-groups reading the same weights together, without splitting a sum.
    const uint32_t recorded = step_width(width);
    const uint32_t tiles = (recorded + 7) / 8;
    width = recorded / tiles;
    out.entry = "matvec_step_" + std::to_string(width);
    out.local_x = arch.vector_sg * tiles;
  } else {
    out.entry = "matvec";
    out.local_x = arch.vector_sg * 4;
    out.rows_per_wg *= 4;
  }
  out.module = model_ops::mv_module(type, out.lanes, width);
  return out;
}

struct MoeDecodeLayout {
  std::string module;
  uint32_t rows_per_wg = 4;
  uint32_t local_x = 64;
};

inline MoeDecodeLayout select_moe_decode(const ze::ArchProfile &arch, uint32_t type, uint32_t width, bool down) {
  MoeDecodeLayout out;
  out.module = model_ops::moe_module(type, width, down);
  if (out.module.empty()) {
    out.rows_per_wg = down ? 16u : 4u;
    out.local_x = 64;
    return out;
  }
  out.rows_per_wg = MOE_WG_ROWS;
  const uint32_t per_sg = down ? MOE_DOWN_ROWS(type, width) : MOE_GU_ROWS(width);
  out.local_x = arch.vector_sg * MOE_WG_ROWS / per_sg;
  return out;
}

struct QgemmLayout {
  std::string module;
  uint32_t wg = 64;
  bool wide = false;
  bool banded = false;
};

inline const char *wide_gate_suffix(uint32_t ff) {
  return ff && ff % 160 == 0 ? "_wide" : "_wide128";
}

inline QgemmLayout select_qgemm_gate_up(const ze::ArchProfile &arch, uint32_t type, uint32_t ff, uint32_t embd,
                                        bool file_layout, bool is_spirv, bool has_wide_module = true) {
  QgemmLayout out;
  out.module = model_ops::qgemm_module(type, file_layout);
  const bool wide_type =
      file_layout ? (type == QT_IQ2_S) : (type == QT_IQ2_S || type == QT_IQ3_XXS || type == QT_IQ3_S);
  const bool wide_ff = ff && (ff % 160 == 0 || ff % 128 == 0);
  if (arch.prefer_qgemm_wide && !is_spirv && wide_ff && embd == 2560 && has_wide_module && wide_type) {
    out.module += wide_gate_suffix(ff);
    out.wg = ff % 160 == 0 ? 160 : 128;
    out.wide = true;
  }
  return out;
}

inline QgemmLayout select_qgemm_down(const ze::ArchProfile &arch, uint32_t type, bool file_layout, bool allow_bands,
                                     bool has_banded_module = true) {
  QgemmLayout out;
  out.module = model_ops::qgemm_module(type, file_layout);
  const bool band_type = (type == QT_Q5_K || type == QT_Q6_K);
  if (!file_layout && allow_bands && arch.prefer_qgemm_down_bands && has_banded_module && band_type) {
    out.module += "_banded";
    out.banded = true;
  }
  return out;
}

struct PromptAttnLayout {
  uint32_t sub_groups = 16;
  uint32_t local_x = 256;
  uint32_t rows_per_wg = 1;
};

inline PromptAttnLayout select_prompt_attn(const ze::ArchProfile &arch, uint32_t nq_heads, uint32_t hp,
                                           uint32_t default_xmx_sg) {
  const uint32_t sg = (nq_heads == 16u) ? 16u : default_xmx_sg;
  return {sg, arch.vector_sg * sg, sg / (hp / 8u)};
}

struct NanoPromptLayout {
  uint32_t groups, local_x;
};

inline NanoPromptLayout select_nano_prompt(const ze::ArchProfile &arch, uint32_t heads, uint32_t rows) {
  const uint32_t tiles = rows * (heads / 8);
  if (arch.is_hpg()) return {tiles, 128};
  return {(tiles + 7) / 8, 256};
}

struct VisionAttnLayout {
  uint32_t local_x = 16;
  uint32_t rows_per_wg = 16;
};

inline VisionAttnLayout select_vision_attn(const ze::ArchProfile &arch) {
  return {arch.vector_sg, 16u};
}

enum class GdnPromptMode { recurrent, chunked_wy };

inline GdnPromptMode select_gdn_prompt(const ze::ArchProfile &arch, bool has_chunked_module) {
  return (arch.supports_chunked_wy && has_chunked_module) ? GdnPromptMode::chunked_wy : GdnPromptMode::recurrent;
}

// Nano's Xe-HPG kernel solves the triangular system in FP32 without TF32 XMX.
inline GdnPromptMode select_gdp_prompt(const ze::ArchProfile &arch, bool has_chunked_module) {
  if (arch.is_hpg() && has_chunked_module) return GdnPromptMode::chunked_wy;
  return select_gdn_prompt(arch, has_chunked_module);
}

enum class HcCombineMode { fused, split_pair };

inline HcCombineMode select_hc_combine(const ze::ArchProfile &arch) {
  return arch.prefer_split_hc_combine ? HcCombineMode::split_pair : HcCombineMode::fused;
}

}  // namespace engine::kernel_layout
