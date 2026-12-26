// Host checks for device weight layout selection, sizing, and exact pack/unpack round-trips (ADR-0108).
#include "load/weight_layout.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#include "quant.h"
#include "test_util.h"

using namespace engine;

namespace {

constexpr uint32_t make_ip(uint32_t major, uint32_t rel, uint32_t rev) {
  return (major << 22) | (rel << 14) | rev;
}

}  // namespace

int main() {
  const ze::ArchProfile b60 = ze::build_arch_profile(make_ip(20, 1, 0), 0xe211, false);
  const ze::ArchProfile acm = ze::build_arch_profile(make_ip(12, 55, 8), 0x56a0, false);
  const ze::ArchProfile xe3 = ze::build_arch_profile(make_ip(30, 0, 0), 0, false);

  // Preferred layouts preserve existing runtime formats in phase 3.
  for (const auto &arch : {b60, acm, xe3}) {
    for (uint32_t raw : {QT_F32, QT_F16, QT_BF16}) {
      EXPECT(preferred_weight_layout(arch, raw, WeightRole::dense) == WeightLayout::row_major, "raw dense row_major");
      EXPECT(preferred_weight_layout(arch, raw, WeightRole::embedding) == WeightLayout::row_major,
             "raw embedding row_major");
    }
    EXPECT(preferred_weight_layout(arch, QT_Q4_K, WeightRole::dense) == WeightLayout::quant_runs,
           "quant dense quant_runs");
    EXPECT(preferred_weight_layout(arch, QT_IQ2_S, WeightRole::cached_expert) == WeightLayout::quant_runs,
           "quant cached expert quant_runs");
    EXPECT(preferred_weight_layout(arch, QT_IQ2_S, WeightRole::streamed_expert) == WeightLayout::quant_file,
           "quant streamed expert quant_file");
  }

  // Byte sizing (aligned and unaligned).
  EXPECT(packed_weight_bytes(WeightLayout::row_major, QT_BF16, 13, 32) == 13u * 32u * 2u, "row_major bytes");
  EXPECT(packed_weight_bytes(WeightLayout::vnni_8x16, QT_BF16, 13, 32) == 16u * 32u * 2u,
         "vnni_8x16 pads rows to 8");
  EXPECT(packed_weight_bytes(WeightLayout::vnni_8x16, QT_F16, 16, 32) == 16u * 32u * 2u, "vnni_8x16 aligned bytes");
  EXPECT(packed_weight_bytes(WeightLayout::quant_runs, QT_Q4_K, 4, 512) == runs_bytes(QT_Q4_K, 8), "quant_runs bytes");
  EXPECT(packed_weight_bytes(WeightLayout::quant_file, QT_Q4_K, 4, 512) == 8u * quant_block_bytes(QT_Q4_K),
         "quant_file bytes");

  // row_major round-trip with multi-slice gather.
  {
    constexpr uint64_t rows = 4, cols = 16;
    std::vector<uint16_t> src(rows * cols);
    for (size_t i = 0; i < src.size(); i++) src[i] = static_cast<uint16_t>(0x1000u + i);
    const std::vector<SliceSpec> specs = {
        {reinterpret_cast<const uint8_t *>(src.data()), cols * 2u, 2, 2, 0, cols},
        {reinterpret_cast<const uint8_t *>(src.data()), cols * 2u, 0, 2, 0, cols},
    };
    std::vector<uint8_t> packed(packed_weight_bytes(WeightLayout::row_major, QT_BF16, rows, cols));
    std::vector<uint8_t> unpacked(packed.size());
    pack_weight(WeightLayout::row_major, QT_BF16, specs, rows, cols, packed.data());
    unpack_weight(WeightLayout::row_major, QT_BF16, packed.data(), rows, cols, unpacked.data());
    EXPECT(std::memcmp(packed.data(), unpacked.data(), packed.size()) == 0, "row_major round-trip");
    EXPECT(*reinterpret_cast<const uint16_t *>(unpacked.data()) == src[2 * cols], "row_major gathered row order");
  }

  // quant_runs and quant_file round-trips across multiple quant types and multi-slice gather.
  for (uint32_t type : {QT_Q8_0, QT_Q4_K, QT_IQ2_S}) {
    const uint64_t qk = quant_block_values(type), bb = quant_block_bytes(type);
    const uint64_t rows = 4, bpr = 3, cols = bpr * qk;
    std::vector<uint8_t> src(rows * bpr * bb);
    for (size_t i = 0; i < src.size(); i++) src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
    const std::vector<SliceSpec> full = {{src.data(), bpr * bb, 0, rows, 0, bpr}};
    for (WeightLayout layout : {WeightLayout::quant_runs, WeightLayout::quant_file}) {
      std::vector<uint8_t> packed(packed_weight_bytes(layout, type, rows, cols));
      std::vector<uint8_t> unpacked(src.size());
      pack_weight(layout, type, full, rows, cols, packed.data());
      unpack_weight(layout, type, packed.data(), rows, cols, unpacked.data());
      EXPECT(src == unpacked, "quant round-trip type %u layout %u", type, static_cast<unsigned>(layout));
    }
    // Multi-slice gather: take block 2..3 and 0..1 from rows 1 and 3.
    const std::vector<SliceSpec> gathered = {
        {src.data(), bpr * bb, 1, 1, 2, 1},
        {src.data(), bpr * bb, 1, 1, 0, 1},
        {src.data(), bpr * bb, 3, 1, 2, 1},
        {src.data(), bpr * bb, 3, 1, 0, 1},
    };
    std::vector<uint8_t> expect_rows(4 * bb);
    std::memcpy(expect_rows.data() + 0 * bb, src.data() + (1 * bpr + 2) * bb, bb);
    std::memcpy(expect_rows.data() + 1 * bb, src.data() + (1 * bpr + 0) * bb, bb);
    std::memcpy(expect_rows.data() + 2 * bb, src.data() + (3 * bpr + 2) * bb, bb);
    std::memcpy(expect_rows.data() + 3 * bb, src.data() + (3 * bpr + 0) * bb, bb);
    std::vector<uint8_t> packed(packed_weight_bytes(WeightLayout::quant_runs, type, 2, 2 * qk));
    std::vector<uint8_t> unpacked(expect_rows.size());
    pack_weight(WeightLayout::quant_runs, type, gathered, 2, 2 * qk, packed.data());
    unpack_weight(WeightLayout::quant_runs, type, packed.data(), 2, 2 * qk, unpacked.data());
    EXPECT(unpacked == expect_rows, "quant_runs multi-slice round-trip type %u", type);
  }

  // vnni_8x16 round-trip for aligned and unaligned row counts, plus exact gemm_hpg.cl layout check.
  for (uint64_t rows : {uint64_t{8}, uint64_t{13}, uint64_t{16}}) {
    constexpr uint64_t cols = 32;
    std::vector<uint16_t> src(rows * cols);
    for (uint64_t r = 0; r < rows; r++)
      for (uint64_t c = 0; c < cols; c++) src[r * cols + c] = static_cast<uint16_t>(r * 256u + c + 1u);
    const std::vector<SliceSpec> specs = {{reinterpret_cast<const uint8_t *>(src.data()), cols * 2u, 0, rows, 0, cols}};
    std::vector<uint8_t> packed(packed_weight_bytes(WeightLayout::vnni_8x16, QT_BF16, rows, cols));
    pack_weight(WeightLayout::vnni_8x16, QT_BF16, specs, rows, cols, packed.data());

    const auto *words = reinterpret_cast<const uint32_t *>(packed.data());
    const uint64_t n_tiles = (rows + 7u) / 8u, k_tiles = cols / 16u;
    for (uint64_t nt = 0; nt < n_tiles; nt++) {
      for (uint64_t kt = 0; kt < k_tiles; kt++) {
        for (uint64_t p = 0; p < 8u; p++) {
          for (uint64_t lane = 0; lane < 8u; lane++) {
            const uint64_t row = nt * 8u + lane;
            const uint32_t got = words[((nt * k_tiles + kt) * 8u + p) * 8u + lane];
            uint32_t want = 0u;
            if (row < rows) {
              want = static_cast<uint32_t>(src[row * cols + kt * 16u + 2u * p]) |
                     (static_cast<uint32_t>(src[row * cols + kt * 16u + 2u * p + 1u]) << 16);
            }
            EXPECT(got == want, "vnni_8x16 mismatch at nt=%llu kt=%llu p=%llu lane=%llu",
                   (unsigned long long)nt, (unsigned long long)kt, (unsigned long long)p, (unsigned long long)lane);
          }
        }
      }
    }

    std::vector<uint16_t> unpacked(src.size(), 0xbeefu);
    unpack_weight(WeightLayout::vnni_8x16, QT_BF16, packed.data(), rows, cols,
                  reinterpret_cast<uint8_t *>(unpacked.data()));
    EXPECT(unpacked == src, "vnni_8x16 round-trip rows=%llu", (unsigned long long)rows);
  }

  // Validation errors.
  bool bad_type = false;
  try {
    (void)packed_weight_bytes(WeightLayout::vnni_8x16, QT_F32, 8, 16);
  } catch (const std::invalid_argument &) {
    bad_type = true;
  }
  EXPECT(bad_type, "vnni_8x16 rejects QT_F32");
  bool bad_cols = false;
  try {
    (void)packed_weight_bytes(WeightLayout::vnni_8x16, QT_BF16, 8, 24);
  } catch (const std::invalid_argument &) {
    bad_cols = true;
  }
  EXPECT(bad_cols, "vnni_8x16 rejects cols %% 16 != 0");
  return 0;
}
