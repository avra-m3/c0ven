// Host checks for kernel layout descriptors and selectors across Xe architectures (ADR-0108).
#include "models/shared/kernel_layout.h"
#include "test_util.h"

using namespace engine;
namespace kl = engine::kernel_layout;

namespace {

constexpr uint32_t make_ip(uint32_t major, uint32_t rel, uint32_t rev) {
  return (major << 22) | (rel << 14) | rev;
}

}  // namespace

int main() {
  {
    shared::ExpertBank bank{3, 1, 512, 10, 768, 4096, 768};
    const auto spec = ExpertProduct::relu2(768, 4096, ExpertOutput::rank_scatter);
    kl::RouteCapacity cap{512, 10, 8, 10, 768, 0, ExpertOutput::rank_scatter};
    cap.check(bank, spec, 8192);
    auto reject = [&](auto capacity, auto b, uint32_t prompt = 64) {
      try {
        capacity.check(b, spec, prompt);
        EXPECT(false, "accepted incompatible execution layout");
      } catch (const std::invalid_argument &) {
      }
    };
    reject(cap, bank, UINT32_MAX);
    for (auto bad : {&cap.packet_ids, &cap.packet_inputs, &cap.step_rows, &cap.experts, &cap.used}) {
      --*bad;
      reject(cap, bank);
      ++*bad;
    }
    cap.output = ExpertOutput::weighted_sum;
    reject(cap, bank);
    cap.output = spec.output;
    cap.group_threads = MOE_GROUP_WG(16);
    reject(cap, bank);
    cap.group_threads = MOE_GROUP_WG(8);
    cap.packet_ids = cap.used = bank.used = 17;
    reject(cap, bank);
    EXPECT(kl::route_tiles(65, 8, 256) == 265, "partial last tile");
  }
  const ze::ArchProfile b60 = ze::build_arch_profile(make_ip(20, 1, 0), 0xe211, false);
  const ze::ArchProfile b580 = ze::build_arch_profile(make_ip(20, 2, 0), 0xe20b, false);
  const ze::ArchProfile acm_g10 = ze::build_arch_profile(make_ip(12, 55, 8), 0x56a0, false);
  const ze::ArchProfile acm_g11 = ze::build_arch_profile(make_ip(12, 56, 5), 0x56a5, false);
  const ze::ArchProfile acm_g12 = ze::build_arch_profile(make_ip(12, 57, 0), 0x56c0, false);
  const ze::ArchProfile xe3 = ze::build_arch_profile(make_ip(30, 0, 0), 0, false);

  // GEMM layout selection and banding rules.
  {
    const auto g = kl::select_gemm(b60, true, 2560, 4096, 1024);
    EXPECT(g.module == "gemm_bf16" && g.tile_n == 128 && g.tile_t == 64 && g.local_x == 64 && g.band == 4,
           "B60 default BF16 GEMM");
    EXPECT(g.groups_n(2560) == 20 && g.groups_t(1024) == 16, "GEMM group counts");

    const auto gs = kl::select_gemm(b60, true, 324, 320, 64, 4, 2, 11);
    EXPECT(gs.module == "gemm_bf16_t4n2s11" && gs.tile_n == 352 && gs.tile_t == 32 && gs.local_x == 176 && gs.band == 0,
           "BF16 t4n2s11 GEMM");

    const auto q4_small = kl::select_gemm(b60, false, 2048, 1024, 256, 8, 2, 4, true);
    const auto q4_big = kl::select_gemm(b60, false, 2048, 1024, 512, 8, 2, 4, true);
    EXPECT(q4_small.band == 0 && q4_big.band == 4, "qwen4 band threshold at 512 rows / 4 MiB");

    const auto nano_n = kl::select_nano_gemm(b60, 128, 2048, 256);
    const auto nano_t = kl::select_nano_gemm(b60, 512, 2048, 64);
    const auto nano_f = kl::select_nano_gemm(b60, 512, 2048, 128);
    EXPECT(nano_n.module == "gemm_bf16_t4n1" && nano_n.tile_n == 64 && nano_n.tile_t == 32 && nano_n.band == 0,
           "nano small N GEMM");
    EXPECT(nano_t.module == "gemm_bf16_t4n2" && nano_t.tile_n == 128 && nano_t.tile_t == 32 && nano_t.band == 0,
           "nano small T GEMM");
    EXPECT(nano_f.module == "gemm_bf16" && nano_f.tile_n == 128 && nano_f.tile_t == 64 && nano_f.band == 4,
           "nano full banded GEMM");
  }

  // XMX matvec split-K layout.
  {
    const auto small = kl::select_mv_xmx(b60, 64);
    const auto large = kl::select_mv_xmx(b60, 512);
    const auto fixed = kl::select_mv_xmx(acm_g10, 512, 8);
    EXPECT(small.ksplit == 16 && small.local_x == 256 && large.ksplit == 4 && large.local_x == 64, "mv_xmx split-K");
    EXPECT(fixed.ksplit == 8 && fixed.local_x == 128, "mv_xmx fixed split-K");
    EXPECT(kl::select_nano_mv_xmx(b60, 2048, true).ksplit == 1, "nano ordered ksplit 1");
    EXPECT(kl::select_nano_mv_xmx(b60, 2048, false).ksplit == 8, "nano aligned ksplit 8");
    EXPECT(kl::select_nano_mv_xmx(b60, 2000, false).ksplit == 4, "nano unaligned ksplit 4");
  }

  // Quantized matvec layout.
  {
    const auto b_ks = kl::select_quant_matvec(b60, QT_Q4_K, 2560, 256, 1);
    const auto a_ks = kl::select_quant_matvec(acm_g10, QT_Q4_K, 2560, 256, 1);
    EXPECT(b_ks.entry == "matvec_ks" && b_ks.ksplit == 4 && b_ks.local_x == 64 && b_ks.rows_per_wg == 2,
           "B60 matvec_ks");
    EXPECT(a_ks.entry == "matvec_ks_1", "ACM matvec_ks_1 for width 1");
    const auto b_q8 = kl::select_quant_matvec(b60, QT_Q8_0, 2048, 2560, 12);
    EXPECT(b_q8.token_tiles == 2 && b_q8.entry == "matvec_step_12" && b_q8.groups_n(2560) == 640,
           "Q8_0 compact width 12");
  }

  // MoE decode layout.
  {
    const auto gu = kl::select_moe_decode(b60, QT_IQ2_S, 4, false);
    const auto miss = kl::select_moe_decode(b60, QT_Q4_K, 4, false);
    const auto miss_down = kl::select_moe_decode(b60, QT_Q4_K, 4, true);
    EXPECT(gu.module == "moe_iq2_s_g4" && gu.local_x == 16 * MOE_WG_ROWS / MOE_GU_ROWS(4), "MoE gate/up");
    EXPECT(miss.module.empty() && miss.rows_per_wg == 4 && miss.local_x == 64, "MoE gate/up fallback");
    EXPECT(miss_down.module.empty() && miss_down.rows_per_wg == 16 && miss_down.local_x == 64, "MoE down fallback");
  }

  // QGEMM wide (B60 AOT only) and banded (B60 device_id only).
  {
    for (const auto &p : {b60, b580, acm_g10, acm_g11, acm_g12, xe3}) {
      const auto gu = kl::select_qgemm_gate_up(p, QT_IQ2_S, 320, 2560, false, false, true);
      const bool expect_wide = (p.ip_version == make_ip(20, 1, 0));
      EXPECT(gu.wide == expect_wide && gu.wg == (expect_wide ? 160u : 64u), "wide gate/up IP 0x%x", p.ip_version);
      const auto gu_spv = kl::select_qgemm_gate_up(p, QT_IQ2_S, 320, 2560, false, true, true);
      EXPECT(!gu_spv.wide && gu_spv.wg == 64, "no wide gate/up under SPIR-V");
      const auto dn = kl::select_qgemm_down(p, QT_Q5_K, false, true, true);
      const bool expect_band = (p.device_id == 0xe211);
      EXPECT(dn.banded == expect_band, "banded down device 0x%x", p.device_id);
      const auto dn_file = kl::select_qgemm_down(p, QT_Q5_K, true, true, true);
      EXPECT(!dn_file.banded, "no banded down for file layout");
    }
    EXPECT(!kl::select_qgemm_gate_up(b60, QT_IQ3_XXS, 320, 2560, true, false, true).wide,
           "file layout wide only for IQ2_S");
    EXPECT(!kl::select_qgemm_gate_up(b60, QT_IQ2_S, 320, 2560, false, false, false).wide,
           "no wide gate/up when module absent");
    EXPECT(!kl::select_qgemm_down(b60, QT_Q5_K, false, true, false).banded, "no banded down when module absent");
  }

  // Attention, GDN prompt mode, and HC combine mode.
  {
    const auto pa = kl::select_prompt_attn(b60, 16, 16, 16);
    EXPECT(pa.sub_groups == 16 && pa.local_x == 256 && pa.rows_per_wg == 8, "prompt attention geometry");
    const auto va = kl::select_vision_attn(acm_g12);
    EXPECT(va.local_x == 16 && va.rows_per_wg == 16, "vision attention geometry");

    EXPECT(kl::select_gdn_prompt(b60, true) == kl::GdnPromptMode::chunked_wy, "B60 chunked WY");
    EXPECT(kl::select_gdn_prompt(b60, false) == kl::GdnPromptMode::recurrent, "B60 recurrent without module");
    EXPECT(kl::select_gdn_prompt(b580, true) == kl::GdnPromptMode::chunked_wy, "B580 chunked WY");
    for (const auto &card : {acm_g10, acm_g11, acm_g12, b60}) {
      EXPECT(kl::select_gdp_prompt(card, true) == kl::GdnPromptMode::chunked_wy, "Nano chunked prompt");
      EXPECT(kl::select_gdp_prompt(card, false) == kl::GdnPromptMode::recurrent, "Nano without GDP module");
    }
    EXPECT(kl::select_gdn_prompt(acm_g10, true) == kl::GdnPromptMode::recurrent, "ACM G10 recurrent");
    EXPECT(kl::select_gdn_prompt(acm_g11, true) == kl::GdnPromptMode::recurrent, "ACM G11 recurrent");
    EXPECT(kl::select_gdn_prompt(acm_g12, true) == kl::GdnPromptMode::recurrent, "ACM G12 recurrent");
    EXPECT(kl::select_gdn_prompt(xe3, true) == kl::GdnPromptMode::chunked_wy, "Xe3 chunked WY");

    EXPECT(kl::select_hc_combine(b60) == kl::HcCombineMode::fused, "B60 fused HC combine");
    EXPECT(kl::select_hc_combine(acm_g10) == kl::HcCombineMode::split_pair, "ACM split HC combine");
  }
  return 0;
}
