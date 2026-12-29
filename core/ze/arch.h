// Intel Xe architecture family classification, capabilities, and runtime quirk profiles (ADR-0125).
#pragma once

#include <cstdint>
#include <string>

namespace engine::ze {

enum class ArchFamily {
  unknown,
  xe_hpg,
  xe2,
  xe3,
};

// Canonical directory name for kernels/arch/<family>/ and kernels/spirv/<family>/.
const char *arch_family_name(ArchFamily family);
// Human-readable name for error messages and diagnostics.
const char *arch_family_label(ArchFamily family);
// Suggested ENGINE_AOT_DEVICES values for an architecture family.
const char *arch_family_devices_hint(ArchFamily family);
// Maps Level Zero ze_device_ip_version_ext_t to an architecture family.
ArchFamily arch_family_from_ip(uint32_t ip_version);
// Formats ip_version as "major.release.revision", or "" when unreported.
std::string format_ip_version(uint32_t ip_version);

struct ArchProfile {
  ArchFamily family = ArchFamily::unknown;
  uint32_t ip_version = 0;
  uint32_t device_id = 0;

  // Hardware geometry and ISA capabilities.
  uint32_t vector_sg = 16;
  uint32_t xmx_sg = 16;
  uint32_t dpas_m = 8;
  uint32_t dpas_k = 16;
  bool has_block2d = false;
  bool has_tf32_xmx = false;
  bool has_dpas_first_wa = false;

  // Runtime quirk flags (environment overrides applied when requested).
  bool host_flag_polling = true;
  bool writeback_mapping = false;
  bool copy_2d_arena = true;

  // SKU and family tuning flags.
  bool prefer_qgemm_wide = false;
  bool prefer_qgemm_down_bands = false;
  bool prefer_split_hc_combine = false;
  bool prefer_hpg_short_matvec = false;
  bool prefer_single_sg_matvec_bf16 = false;
  bool prefer_simd16_bf16_mv = false;
  bool prefer_packed_gemm = false;
  bool supports_chunked_wy = false;

  bool is_hpg() const { return family == ArchFamily::xe_hpg; }
  bool is_xe2() const { return family == ArchFamily::xe2; }
};

ArchProfile build_arch_profile(uint32_t ip_version, uint32_t device_id = 0, bool apply_env_overrides = true);

}  // namespace engine::ze
