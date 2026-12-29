#include "ze/arch.h"

#include <cstdlib>
#include <cstring>

namespace engine::ze {

namespace {

bool env_override(const char *name, bool current) {
  const char *v = std::getenv(name);
  if (!v || !*v) return current;
  return std::strcmp(v, "0") != 0;
}

constexpr uint32_t kIpBmgG21 = (20u << 22) | (1u << 14);
constexpr uint32_t kDevArcProB60 = 0xe211;

}  // namespace

const char *arch_family_name(ArchFamily family) {
  switch (family) {
    case ArchFamily::xe_hpg: return "xe_hpg";
    case ArchFamily::xe2: return "xe2";
    case ArchFamily::xe3: return "xe3";
    case ArchFamily::unknown: return "";
  }
  return "";
}

const char *arch_family_label(ArchFamily family) {
  switch (family) {
    case ArchFamily::xe_hpg: return "Xe-HPG (Alchemist)";
    case ArchFamily::xe2: return "Xe2 (Battlemage)";
    case ArchFamily::xe3: return "Xe3";
    case ArchFamily::unknown: return "unknown";
  }
  return "unknown";
}

const char *arch_family_devices_hint(ArchFamily family) {
  switch (family) {
    case ArchFamily::xe_hpg: return "acm-g10/acm-g11/acm-g12";
    case ArchFamily::xe2: return "bmg-g21/bmg-g31";
    case ArchFamily::xe3: return "ptl";
    case ArchFamily::unknown: return "bmg-g21/bmg-g31";
  }
  return "bmg-g21/bmg-g31";
}

ArchFamily arch_family_from_ip(uint32_t ip_version) {
  const uint32_t major = ip_version >> 22;
  const uint32_t rel = (ip_version >> 14) & 0xff;
  if (major == 12 && rel >= 55 && rel <= 57) return ArchFamily::xe_hpg;
  if (major == 20) return ArchFamily::xe2;
  if (major == 30) return ArchFamily::xe3;
  return ArchFamily::unknown;
}

std::string format_ip_version(uint32_t ip_version) {
  if (!ip_version) return "";
  return std::to_string(ip_version >> 22) + "." + std::to_string((ip_version >> 14) & 0xff) + "." +
         std::to_string(ip_version & 0x3f);
}

ArchProfile build_arch_profile(uint32_t ip_version, uint32_t device_id, bool apply_env_overrides) {
  ArchProfile p;
  p.ip_version = ip_version;
  p.device_id = device_id;
  p.family = arch_family_from_ip(ip_version);

  switch (p.family) {
    case ArchFamily::xe_hpg:
      p.vector_sg = 16;
      p.xmx_sg = 8;
      p.dpas_m = 8;
      p.dpas_k = 16;
      p.has_block2d = false;
      p.has_tf32_xmx = false;
      p.has_dpas_first_wa = true;
      p.host_flag_polling = false;
      p.writeback_mapping = true;
      p.copy_2d_arena = false;
      p.prefer_split_hc_combine = true;
      p.prefer_hpg_short_matvec = true;
      p.prefer_single_sg_matvec_bf16 = true;
      p.prefer_simd16_bf16_mv = true;
      p.prefer_packed_gemm = true;
      p.supports_chunked_wy = false;
      break;
    case ArchFamily::xe2:
      p.vector_sg = 16;
      p.xmx_sg = 16;
      p.dpas_m = 8;
      p.dpas_k = 16;
      p.has_block2d = true;
      p.has_tf32_xmx = true;
      p.has_dpas_first_wa = false;
      p.host_flag_polling = true;
      p.writeback_mapping = false;
      p.copy_2d_arena = true;
      p.prefer_qgemm_wide = (ip_version == kIpBmgG21);
      p.prefer_qgemm_down_bands = (device_id == kDevArcProB60);
      p.supports_chunked_wy = p.has_block2d && p.has_tf32_xmx;
      break;
    case ArchFamily::xe3:
      p.vector_sg = 16;
      p.xmx_sg = 16;
      p.dpas_m = 8;
      p.dpas_k = 16;
      p.has_block2d = true;
      p.has_tf32_xmx = true;
      p.has_dpas_first_wa = false;
      p.host_flag_polling = true;
      p.writeback_mapping = false;
      p.copy_2d_arena = true;
      p.supports_chunked_wy = p.has_block2d && p.has_tf32_xmx;
      break;
    case ArchFamily::unknown:
      p.vector_sg = 16;
      p.xmx_sg = 16;
      p.dpas_m = 8;
      p.dpas_k = 16;
      p.has_block2d = false;
      p.has_tf32_xmx = false;
      p.has_dpas_first_wa = false;
      p.host_flag_polling = true;
      p.writeback_mapping = false;
      p.copy_2d_arena = true;
      p.supports_chunked_wy = false;
      break;
  }

  if (apply_env_overrides) {
    p.host_flag_polling = !env_override("ENGINE_NO_HOST_POLL", !p.host_flag_polling);
    p.writeback_mapping = env_override("ENGINE_STAGE_FLUSH", p.writeback_mapping);
    p.copy_2d_arena = !env_override("ENGINE_1D_STAGE_COPY", !p.copy_2d_arena);
  }
  return p;
}

}  // namespace engine::ze
