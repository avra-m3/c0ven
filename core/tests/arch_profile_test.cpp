// Host checks for Intel Xe architecture profile classification, capabilities, and environment overrides (ADR-0125).
#include <cstdlib>
#include <string>

#include "test_util.h"
#include "ze/arch.h"
#include "ze/ze.h"

using namespace engine;

namespace {

constexpr uint32_t make_ip(uint32_t major, uint32_t rel, uint32_t rev) {
  return (major << 22) | (rel << 14) | rev;
}

}  // namespace

int main() {
  using ze::ArchFamily;

  EXPECT(ze::arch_family_from_ip(0) == ArchFamily::unknown, "unreported IP is unknown");
  EXPECT(ze::arch_family_from_ip(make_ip(12, 0, 0)) == ArchFamily::unknown, "TGL is unknown");
  EXPECT(ze::arch_family_from_ip(make_ip(12, 60, 7)) == ArchFamily::unknown, "PVC is unknown");
  EXPECT(ze::arch_family_from_ip(make_ip(12, 70, 4)) == ArchFamily::unknown, "MTL is unknown");
  for (uint32_t ip : {make_ip(12, 55, 0), make_ip(12, 55, 8), make_ip(12, 56, 5), make_ip(12, 57, 0)})
    EXPECT(ze::arch_family_from_ip(ip) == ArchFamily::xe_hpg, "DG2 IP 0x%x maps to xe_hpg", ip);
  EXPECT(ze::arch_family_from_ip(make_ip(20, 1, 0)) == ArchFamily::xe2, "BMG-G21 maps to xe2");
  EXPECT(ze::arch_family_from_ip(make_ip(20, 2, 0)) == ArchFamily::xe2, "BMG-G31 maps to xe2");
  EXPECT(ze::arch_family_from_ip(make_ip(20, 4, 0)) == ArchFamily::xe2, "LNL maps to xe2");
  EXPECT(ze::arch_family_from_ip(make_ip(30, 0, 0)) == ArchFamily::xe3, "IP 30.0.0 maps to xe3");

  EXPECT(std::string(ze::arch_family_name(ArchFamily::xe_hpg)) == "xe_hpg", "xe_hpg directory name");
  EXPECT(std::string(ze::arch_family_name(ArchFamily::xe2)) == "xe2", "xe2 directory name");
  EXPECT(std::string(ze::arch_family_name(ArchFamily::xe3)) == "xe3", "xe3 directory name");
  EXPECT(std::string(ze::arch_family_name(ArchFamily::unknown)).empty(), "unknown directory name empty");
  EXPECT(ze::format_ip_version(make_ip(20, 1, 0)) == "20.1.0", "format 20.1.0");
  EXPECT(ze::format_ip_version(make_ip(12, 55, 8)) == "12.55.8", "format 12.55.8");
  EXPECT(ze::format_ip_version(0).empty(), "format 0 empty");

  const ze::ArchProfile b60 = ze::build_arch_profile(make_ip(20, 1, 0), 0xe211, false);
  EXPECT(b60.family == ze::ArchFamily::xe2 && !b60.is_hpg(), "B60 family flags");
  EXPECT(b60.vector_sg == 16 && b60.xmx_sg == 16 && b60.dpas_m == 8 && b60.dpas_k == 16, "B60 geometry");
  EXPECT(b60.has_block2d && b60.has_tf32_xmx && !b60.has_dpas_first_wa, "B60 ISA caps");
  EXPECT(b60.host_flag_polling && !b60.writeback_mapping && b60.copy_2d_arena, "B60 quirks");
  EXPECT(b60.prefer_qgemm_wide && b60.prefer_qgemm_down_bands && b60.supports_chunked_wy, "B60 tuning");
  EXPECT(!b60.prefer_split_hc_combine && !b60.prefer_hpg_short_matvec && !b60.prefer_single_sg_matvec_bf16 &&
             !b60.prefer_simd16_bf16_mv && !b60.prefer_packed_gemm,
         "B60 no HPG flags");

  const ze::ArchProfile b580 = ze::build_arch_profile(make_ip(20, 2, 0), 0xe20b, false);
  EXPECT(b580.family == ze::ArchFamily::xe2 && !b580.prefer_qgemm_wide && !b580.prefer_qgemm_down_bands, "B580 tuning");
  EXPECT(b580.supports_chunked_wy && !b580.prefer_single_sg_matvec_bf16 && !b580.prefer_simd16_bf16_mv &&
             !b580.prefer_packed_gemm,
         "B580 supports chunked WY");

  const ze::ArchProfile acm = ze::build_arch_profile(make_ip(12, 55, 8), 0x56a0, false);
  EXPECT(acm.is_hpg() && acm.family == ze::ArchFamily::xe_hpg, "ACM family flags");
  EXPECT(acm.vector_sg == 16 && acm.xmx_sg == 8 && acm.dpas_m == 8 && acm.dpas_k == 16, "ACM geometry");
  EXPECT(!acm.has_block2d && !acm.has_tf32_xmx && acm.has_dpas_first_wa, "ACM ISA caps");
  EXPECT(!acm.host_flag_polling && acm.writeback_mapping && !acm.copy_2d_arena, "ACM quirks");
  EXPECT(acm.prefer_split_hc_combine && acm.prefer_hpg_short_matvec && acm.prefer_single_sg_matvec_bf16 &&
             acm.prefer_simd16_bf16_mv && acm.prefer_packed_gemm && !acm.supports_chunked_wy,
         "ACM tuning");

  const ze::ArchProfile xe3 = ze::build_arch_profile(make_ip(30, 0, 0), 0, false);
  EXPECT(xe3.family == ArchFamily::xe3 && xe3.has_block2d && xe3.supports_chunked_wy &&
             !xe3.prefer_single_sg_matvec_bf16 && !xe3.prefer_simd16_bf16_mv && !xe3.prefer_packed_gemm,
         "Xe3 defaults");

  // Environment overrides adjust quirk flags cleanly on both families.
  EXPECT(!setenv("ENGINE_NO_HOST_POLL", "1", 1), "set ENGINE_NO_HOST_POLL");
  EXPECT(!setenv("ENGINE_STAGE_FLUSH", "1", 1), "set ENGINE_STAGE_FLUSH");
  EXPECT(!setenv("ENGINE_1D_STAGE_COPY", "1", 1), "set ENGINE_1D_STAGE_COPY");
  const ze::ArchProfile b60_ov = ze::build_arch_profile(make_ip(20, 1, 0), 0xe211, true);
  EXPECT(!b60_ov.host_flag_polling && b60_ov.writeback_mapping && !b60_ov.copy_2d_arena, "B60 env overrides");
  EXPECT(!setenv("ENGINE_NO_HOST_POLL", "0", 1), "clear ENGINE_NO_HOST_POLL");
  EXPECT(!setenv("ENGINE_STAGE_FLUSH", "0", 1), "clear ENGINE_STAGE_FLUSH");
  EXPECT(!setenv("ENGINE_1D_STAGE_COPY", "0", 1), "clear ENGINE_1D_STAGE_COPY");
  const ze::ArchProfile acm_ov = ze::build_arch_profile(make_ip(12, 55, 8), 0x56a0, true);
  EXPECT(acm_ov.host_flag_polling && !acm_ov.writeback_mapping && acm_ov.copy_2d_arena, "ACM env overrides");
  unsetenv("ENGINE_NO_HOST_POLL");
  unsetenv("ENGINE_STAGE_FLUSH");
  unsetenv("ENGINE_1D_STAGE_COPY");

  ze::Card card;
  card.ip_version = make_ip(12, 56, 5);
  EXPECT(card.is_hpg() && card.profile().is_hpg() && card.profile().xmx_sg == 8, "Card::profile fallback");
  return 0;
}
