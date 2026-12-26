#include "load/weight_layout.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "quant.h"

namespace engine {

namespace {

bool is_raw_type(uint32_t type) { return type == QT_F32 || type == QT_F16 || type == QT_BF16; }
bool is_raw16_type(uint32_t type) { return type == QT_F16 || type == QT_BF16; }

void copy_slices_sequential(uint32_t type, const std::vector<SliceSpec> &specs, uint8_t *dst, uint64_t expected_bytes) {
  const uint32_t bb = quant_block_bytes(type);
  if (!bb) throw std::invalid_argument("unsupported weight type " + std::to_string(type));
  uint64_t written = 0;
  uint8_t *out = dst;
  for (const SliceSpec &s : specs) {
    const uint64_t chunk = s.nblk * bb;
    for (uint64_t r = 0; r < s.rows; r++) {
      if (written + chunk > expected_bytes) throw std::invalid_argument("weight slices exceed destination buffer");
      std::memcpy(out, s.base + (s.row0 + r) * s.row_bytes + s.blk0 * bb, chunk);
      out += chunk;
      written += chunk;
    }
  }
  if (written != expected_bytes) throw std::invalid_argument("weight slices do not match destination shape");
}

void validate_vnni(uint32_t type, uint64_t cols) {
  if (!is_raw16_type(type)) throw std::invalid_argument("vnni_8x16 requires QT_F16 or QT_BF16");
  if (cols % 16u != 0u) throw std::invalid_argument("vnni_8x16 requires cols divisible by 16");
}

void validate_grid(uint32_t type, uint64_t cols) {
  const uint32_t bb = quant_block_bytes(type);
  const uint32_t qk = quant_block_values(type);
  if (!bb || !qk) throw std::invalid_argument("unsupported weight type " + std::to_string(type));
  if (cols % qk != 0u) throw std::invalid_argument("weight cols do not align to block size");
}

}  // namespace

WeightLayout preferred_weight_layout(const ze::ArchProfile & /*arch*/, uint32_t type, WeightRole role) {
  if (is_raw_type(type)) return WeightLayout::row_major;
  if (role == WeightRole::streamed_expert) return WeightLayout::quant_file;
  return WeightLayout::quant_runs;
}

uint64_t packed_weight_bytes(WeightLayout layout, uint32_t type, uint64_t rows, uint64_t cols) {
  if (layout == WeightLayout::vnni_8x16) {
    validate_vnni(type, cols);
    return wl_vnni_8x16_bytes(rows, cols);
  }
  validate_grid(type, cols);
  const uint64_t blocks = rows * (cols / quant_block_values(type));
  if (layout == WeightLayout::quant_runs) return runs_bytes(type, blocks);
  return blocks * quant_block_bytes(type);
}

void pack_weight(WeightLayout layout, uint32_t type, const std::vector<SliceSpec> &specs, uint64_t rows, uint64_t cols,
                 uint8_t *dst) {
  switch (layout) {
    case WeightLayout::row_major:
    case WeightLayout::quant_file: {
      validate_grid(type, cols);
      const uint64_t bytes = rows * (cols / quant_block_values(type)) * quant_block_bytes(type);
      copy_slices_sequential(type, specs, dst, bytes);
      return;
    }
    case WeightLayout::quant_runs: {
      validate_grid(type, cols);
      to_runs(type, specs, dst);
      return;
    }
    case WeightLayout::vnni_8x16: {
      validate_vnni(type, cols);
      const uint64_t raw_bytes = rows * cols * 2u;
      std::vector<uint8_t> raw(raw_bytes);
      copy_slices_sequential(type, specs, raw.data(), raw_bytes);
      const auto *src_rows = reinterpret_cast<const uint16_t *>(raw.data());
      const uint64_t out_bytes = wl_vnni_8x16_bytes(rows, cols);
      std::memset(dst, 0, out_bytes);
      auto *out = reinterpret_cast<uint32_t *>(dst);
      // Matches kernels/arch/xe_hpg/gemm.cl transpose order: [nt][kt][p=0..7][lane=0..7].
      const uint64_t n_tiles = (rows + 7u) / 8u;
      const uint64_t k_tiles = cols / 16u;
      for (uint64_t nt = 0; nt < n_tiles; nt++) {
        for (uint64_t kt = 0; kt < k_tiles; kt++) {
          for (uint64_t p = 0; p < 8u; p++) {
            for (uint64_t lane = 0; lane < 8u; lane++) {
              const uint64_t row = nt * 8u + lane;
              uint32_t word = 0u;
              if (row < rows) {
                const uint16_t lo = src_rows[row * cols + kt * 16u + 2u * p];
                const uint16_t hi = src_rows[row * cols + kt * 16u + 2u * p + 1u];
                word = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
              }
              out[((nt * k_tiles + kt) * 8u + p) * 8u + lane] = word;
            }
          }
        }
      }
      return;
    }
  }
  throw std::invalid_argument("unknown WeightLayout");
}

void unpack_weight(WeightLayout layout, uint32_t type, const uint8_t *src, uint64_t rows, uint64_t cols,
                   uint8_t *dst) {
  switch (layout) {
    case WeightLayout::row_major:
    case WeightLayout::quant_file: {
      validate_grid(type, cols);
      const uint64_t bytes = rows * (cols / quant_block_values(type)) * quant_block_bytes(type);
      std::memcpy(dst, src, bytes);
      return;
    }
    case WeightLayout::quant_runs: {
      validate_grid(type, cols);
      const uint64_t blocks = rows * (cols / quant_block_values(type));
      from_runs(type, src, blocks, dst);
      return;
    }
    case WeightLayout::vnni_8x16: {
      validate_vnni(type, cols);
      const auto *in = reinterpret_cast<const uint32_t *>(src);
      auto *out_rows = reinterpret_cast<uint16_t *>(dst);
      const uint64_t n_tiles = (rows + 7u) / 8u;
      const uint64_t k_tiles = cols / 16u;
      for (uint64_t nt = 0; nt < n_tiles; nt++) {
        for (uint64_t kt = 0; kt < k_tiles; kt++) {
          for (uint64_t p = 0; p < 8u; p++) {
            for (uint64_t lane = 0; lane < 8u; lane++) {
              const uint64_t row = nt * 8u + lane;
              if (row >= rows) continue;
              const uint32_t word = in[((nt * k_tiles + kt) * 8u + p) * 8u + lane];
              out_rows[row * cols + kt * 16u + 2u * p] = static_cast<uint16_t>(word & 0xffffu);
              out_rows[row * cols + kt * 16u + 2u * p + 1u] = static_cast<uint16_t>(word >> 16);
            }
          }
        }
      }
      return;
    }
  }
  throw std::invalid_argument("unknown WeightLayout");
}

}  // namespace engine
