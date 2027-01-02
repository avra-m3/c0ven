// Host checks for kernel layout descriptors and selectors across Xe architectures (ADR-0125).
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
    const auto g = kl::select_gemm(b60, true, 2560, 4096);
    EXPECT(g.module == "gemm_bf16" && g.tile_n == 128 && g.tile_t == 64 && g.local_x == 64 && g.band == 4,
           "B60 default BF16 GEMM");
    EXPECT(g.groups_n(2560) == 20 && g.groups_t(1024) == 16, "GEMM group counts");

    const auto gs = kl::select_gemm(b60, true, 324, 320, 4, 2, 11);
    EXPECT(gs.module == "gemm_bf16_t4n2s11" && gs.tile_n == 352 && gs.tile_t == 32 && gs.local_x == 176 && gs.band == 0,
           "BF16 t4n2s11 GEMM");

    EXPECT(kl::select_gemm(b60, false, 2048, 1024).band == 0, "Qwen4 gate stays unbanded");
    EXPECT(kl::select_gemm(b60, false, 3072, 3072).band == 0, "dense GEMM at the band threshold");
    EXPECT(kl::select_gemm(b60, false, 3072, 3104).band == 4, "dense GEMM above the band threshold");

    const auto nano_n = kl::select_nano_gemm(b60, 128, 2048, 256);
    const auto nano_t = kl::select_nano_gemm(b60, 512, 2048, 64);
    const auto nano_f = kl::select_nano_gemm(b60, 512, 2048, 128);
    EXPECT(nano_n.module == "gemm_bf16_t4n1" && nano_n.tile_n == 64 && nano_n.tile_t == 32 && nano_n.band == 0,
           "nano small N GEMM");
    EXPECT(nano_t.module == "gemm_bf16_t4n2" && nano_t.tile_n == 128 && nano_t.tile_t == 32 && nano_t.band == 0,
           "nano small T GEMM");
    EXPECT(nano_f.module == "gemm_bf16" && nano_f.tile_n == 128 && nano_f.tile_t == 64 && nano_f.band == 4,
           "nano full banded GEMM");

    const uint64_t big_scratch = 64ull << 20;
    EXPECT(!kl::select_packed_gemm(b60, false, 2560, 2560, 512, big_scratch).enabled(), "B60 no packed GEMM");
    const auto pf = kl::select_packed_gemm(acm_g10, true, 2560, 2560, 512, big_scratch);
    EXPECT(pf.enabled() && pf.weight_bytes == 0 && pf.capacity == 512 && pf.band == 4, "ACM dense packed GEMM");
    const auto pb = kl::select_packed_gemm(acm_g10, false, 324, 2560, 384, big_scratch);
    const uint64_t pb_bytes = ((((324ull + 7ull) & ~7ull) * 2560ull * 2ull) + 255ull) & ~255ull;
    EXPECT(pb.enabled() && pb.weight_bytes == pb_bytes && pb.capacity == 384 && pb.band == 0,
           "ACM BF16 packed GEMM");
    EXPECT(!kl::select_packed_gemm(acm_g10, false, 2560, 2560, 512, big_scratch, 1).enabled(),
           "packed GEMM requires mode 0");
    EXPECT(!kl::select_packed_gemm(acm_g10, true, 2564, 2560, 512, big_scratch).enabled(),
           "dense packed GEMM requires N multiple of 8");
    EXPECT(!kl::select_packed_gemm(acm_g10, false, 2560, 2560, 64, big_scratch).enabled(),
           "packed GEMM requires rows >= 128");
    EXPECT(!kl::select_packed_gemm(acm_g10, false, 2560, 2576, 512, big_scratch).enabled(),
           "packed GEMM requires K multiple of 32");
    const uint64_t tight_scratch = pb_bytes + 128ull * 2560ull * 2ull;
    EXPECT(kl::select_packed_gemm(acm_g10, false, 324, 2560, 512, tight_scratch).capacity == 128,
           "packed GEMM rounds capacity to 128");
    EXPECT(!kl::select_packed_gemm(acm_g10, false, 324, 2560, 512, tight_scratch - 256).enabled(),
           "packed GEMM disables when one tile does not fit");
  }

  // XMX matvec split-K layout and Xe-HPG SIMD16 block-read BF16 matvec / HC up-mix selection.
  {
    const auto small = kl::select_mv_xmx(b60, 64);
    const auto large = kl::select_mv_xmx(b60, 512);
    const auto fixed = kl::select_mv_xmx(b60, 512, 2560, 8);
    EXPECT(std::string(small.entry) == "mv_xmx_bf16" && small.ksplit == 16 && small.local_x == 256 &&
               small.rows_per_wg == 16,
           "B60 mv_xmx small");
    EXPECT(std::string(large.entry) == "mv_xmx_bf16" && large.ksplit == 4 && large.local_x == 64 &&
               large.rows_per_wg == 16,
           "B60 mv_xmx large");
    EXPECT(std::string(fixed.entry) == "mv_xmx_bf16" && fixed.ksplit == 8 && fixed.local_x == 128,
           "B60 mv_xmx fixed split-K");

    const auto hpg_small = kl::select_mv_xmx(acm_g10, 48, 2560);
    const auto hpg_mid = kl::select_mv_xmx(acm_g10, 513, 2560);
    const auto hpg_long = kl::select_mv_xmx(acm_g10, 324, 10240);
    const auto hpg_div = kl::select_mv_xmx(acm_g10, 64, 48);
    const auto hpg_big = kl::select_mv_xmx(acm_g10, 1025, 2560);
    const auto hpg_fb = kl::select_mv_xmx(acm_g10, 512, 0, 8);
    EXPECT(std::string(hpg_small.entry) == "mv_bf16_ks_hpg" && hpg_small.ksplit == 8 && hpg_small.local_x == 128 &&
               hpg_small.groups_n(48) == 48,
           "ACM mv_bf16_ks_hpg few rows");
    EXPECT(std::string(hpg_mid.entry) == "mv_bf16_ks_hpg" && hpg_mid.ksplit == 4 && hpg_mid.local_x == 64 &&
               hpg_mid.groups_n(513) == 513,
           "ACM mv_bf16_ks_hpg mid rows");
    EXPECT(std::string(hpg_long.entry) == "mv_bf16_ks_hpg" && hpg_long.ksplit == 8 && hpg_long.local_x == 128,
           "ACM mv_bf16_ks_hpg long K");
    EXPECT(std::string(hpg_div.entry) == "mv_bf16_ks_hpg" && hpg_div.ksplit == 1 && hpg_div.local_x == 16,
           "ACM mv_bf16_ks_hpg ksplit halving");
    EXPECT(std::string(hpg_big.entry) == "mv_bf16_hpg" && hpg_big.rows_per_wg == 8 && hpg_big.local_x == 64 &&
               hpg_big.groups_n(1025) == 129,
           "ACM mv_bf16_hpg >1024 rows");
    EXPECT(std::string(hpg_fb.entry) == "mv_xmx_bf16" && hpg_fb.ksplit == 8 && hpg_fb.local_x == 128,
           "ACM mv_xmx fallback when k=0");

    const auto up_b60 = kl::select_hc_up_mix(b60);
    const auto up_acm = kl::select_hc_up_mix(acm_g10);
    EXPECT(std::string(up_b60.entry) == "hc_up_mix_xmx" && up_b60.local_x == 128 && up_b60.groups_x(10240) == 80,
           "B60 hc_up_mix_xmx");
    EXPECT(std::string(up_acm.entry) == "hc_up_mix_hpg" && up_acm.local_x == 256 && up_acm.groups_x(10240) == 80,
           "ACM hc_up_mix_hpg");

    EXPECT(std::string(kl::select_nano_mv_xmx(b60, 2048, true).entry) == "mv_xmx_bf16_ks" &&
               kl::select_nano_mv_xmx(b60, 2048, true).ksplit == 1,
           "nano ordered ksplit 1");
    EXPECT(kl::select_nano_mv_xmx(b60, 2048, false).ksplit == 8, "nano aligned ksplit 8");
    EXPECT(kl::select_nano_mv_xmx(b60, 2000, false).ksplit == 4, "nano unaligned ksplit 4");
  }

  // matvec_bf16 work-group sizing.
  {
    for (uint32_t lpr : {2u, 4u, 8u, 16u}) {
      const auto b = kl::select_matvec_bf16(b60, lpr);
      const auto a = kl::select_matvec_bf16(acm_g10, lpr);
      EXPECT(b.lpr == lpr && b.local_x == 64u && b.rows_per_wg == 64u / lpr, "B60 matvec_bf16 lpr %u", lpr);
      EXPECT(a.lpr == lpr && a.local_x == 16u && a.rows_per_wg == 16u / lpr, "ACM matvec_bf16 lpr %u", lpr);
      EXPECT(b.groups_n(37u) == (37u + b.rows_per_wg - 1u) / b.rows_per_wg, "B60 matvec_bf16 groups lpr %u", lpr);
      EXPECT(a.groups_n(37u) == (37u + a.rows_per_wg - 1u) / a.rows_per_wg, "ACM matvec_bf16 groups lpr %u", lpr);
    }
  }

  // Quantized matvec layout.
  {
    const auto b_ks = kl::select_quant_matvec(b60, QT_Q4_K, 2560, 256, 1);
    const auto a_ks = kl::select_quant_matvec(acm_g10, QT_Q4_K, 2560, 256, 1);
    EXPECT(b_ks.entry == "matvec_ks" && b_ks.ksplit == 4 && b_ks.local_x == 64 && b_ks.rows_per_wg == 2,
           "B60 matvec_ks");
    EXPECT(a_ks.entry == "matvec_ks_1", "ACM matvec_ks_1 for width 1");
    for (const auto &arch : {b60, acm_g10}) {
      const auto q8 = kl::select_quant_matvec(arch, QT_Q8_0, 2048, 2560, 12);
      EXPECT(q8.entry == "matvec_step_6" && q8.module == "matvec_q8_0_l16" &&
                 q8.local_x == 32 && q8.groups_n(2560) == 2560, "Q8_0 two six-token tiles");
      const auto tail = kl::select_quant_matvec(arch, QT_Q8_0, 512, 2051, 8);
      EXPECT(tail.entry == "matvec_step_8" && tail.local_x == 16 && tail.groups_n(2051) == 513,
             "Q8_0 short rows with a tail");
      const auto head = kl::select_quant_matvec(arch, QT_Q8_0, 4096, 4097, 16);
      EXPECT(head.entry == "matvec_step_8" && head.local_x == 32 && head.groups_n(4097) == 4097,
             "Q8_0 large matrix in two tiles");
      const auto tiles = kl::select_quant_matvec(arch, QT_Q4_K, 2560, 6145, 12);
      EXPECT(tiles.entry == "matvec_step_6" && tiles.local_x == 32 && tiles.groups_n(6145) == 3073,
             "two Q4_K rows per group");
      const auto split = kl::select_quant_matvec(arch, QT_Q4_K, 2560, 256, 16);
      EXPECT(split.entry == "matvec_ks" && split.module == "matvec_q4_k_l8_t16" &&
                 split.ksplit == 4 && split.groups_n(256) == 128, "split K keeps the wide module");
      const auto generic = kl::select_quant_matvec(arch, QT_Q3_K, 2560, 2051, 12);
      EXPECT(generic.entry == "matvec" && generic.module == "matvec_q3_k_l8_t16" &&
                 generic.local_x == 64 && generic.groups_n(2051) == 257, "generic quantised product");
    }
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
      const bool expect_wide = (p.ip_version == make_ip(20, 1, 0));
      for (uint32_t rows : {320u, 640u}) {
        const auto gu = kl::select_qgemm_gate_up(p, QT_IQ2_S, rows, 2560, false, false, true);
        EXPECT(gu.wg == (expect_wide ? 160u : 64u), "wide gate/up IP 0x%x", p.ip_version);
        EXPECT(gu.module == (expect_wide ? "qgemm_iq2_s_wide" : "qgemm_iq2_s"), "wide gate/up module");
      }
      for (uint32_t rows : {128u, 256u, 384u, 512u}) {
        const auto part = kl::select_qgemm_gate_up(p, QT_IQ2_S, rows, 2560, true, false, true);
        EXPECT(part.wg == (expect_wide ? 128u : 64u), "split gate/up IP 0x%x", p.ip_version);
        EXPECT(part.module == (expect_wide ? "qgemm_iq2_s_file_wide128" : "qgemm_iq2_s_file"), "split gate/up module");
        EXPECT(kl::select_qgemm_gate_up(p, QT_IQ2_S, rows, 2560, false, true, true).wg == 64, "split SPIR-V");
        EXPECT(kl::select_qgemm_gate_up(p, QT_IQ3_S, rows, 2560, false, false, false).wg == 64, "split fallback");
      }
      for (uint32_t rows : {192u, 448u}) {
        const auto narrow = kl::select_qgemm_gate_up(p, QT_IQ2_S, rows, 2560, false, false, true);
        EXPECT(narrow.wg == 64u, "unaligned wide gate/up fallback");
      }
      const auto gu_spv = kl::select_qgemm_gate_up(p, QT_IQ2_S, 320, 2560, false, true, true);
      EXPECT(gu_spv.wg == 64, "no wide gate/up under SPIR-V");
      const auto dn = kl::select_qgemm_down(p, QT_Q5_K, false, true, true);
      const bool expect_band = (p.device_id == 0xe211);
      EXPECT(dn.module == (expect_band ? "qgemm_q5_k_banded" : "qgemm_q5_k"), "banded down device 0x%x", p.device_id);
      const auto dn_file = kl::select_qgemm_down(p, QT_Q5_K, true, true, true);
      EXPECT(dn_file.module == "qgemm_q5_k_file", "no banded down for file layout");
    }
    EXPECT(kl::select_qgemm_gate_up(b60, QT_IQ3_XXS, 320, 2560, true, false, true).wg == 64,
           "file layout wide only for IQ2_S");
    EXPECT(kl::select_qgemm_gate_up(b60, QT_IQ2_S, 320, 2560, false, false, false).wg == 64,
           "no wide gate/up when module absent");
    EXPECT(kl::select_qgemm_down(b60, QT_Q5_K, false, true, false).module == "qgemm_q5_k", "no banded down when module absent");
  }

  // Attention, GDN prompt mode, and HC combine mode.
  {
    const auto pa = kl::select_prompt_attn(b60, 16, 16, 16);
    EXPECT(pa.local_x == 256 && pa.rows_per_wg == 8, "prompt attention geometry");
    const auto hp = kl::select_nano_prompt(acm_g12, 16, 9);
    const auto xe = kl::select_nano_prompt(b60, 16, 9);
    EXPECT(hp.groups == 36 && hp.local_x == 128 && xe.groups == 3 && xe.local_x == 256, "Nano prompt geometry");
    EXPECT(kl::select_nano_prompt(acm_g10, 8, 9).groups == 18 && kl::select_nano_prompt(b60, 8, 9).groups == 2,
           "two-card Nano prompt geometry");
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
