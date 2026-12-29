// Allocate the qwen4exp prompt regions and record a list for a chunk width and run count.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "models/qwen4exp/model.h"
#include "models/shared/dflash_record.h"
#include "models/shared/qwen-family/card.h"
#include "models/shared/qwen-family/prompt_events.h"

namespace engine::qwen4exp {

using namespace qwen_family::detail;

namespace {

using namespace qwen_family::prompt_events;

// p_kv16 strides by groups of four head rows, or by pages for a streamed cache.
constexpr uint32_t kKv16Groups = 4096;

// The hyper-connections' down and inject products in one: low_rank + count values per row (324), stored a multiple of
// 16 apart (336: 64-byte rows).
uint32_t lri_w(const Shape &s) { return (s.hc_lr + s.hc + 15) / 16 * 16; }

}  // namespace

void Model::load_prompt(Card &card) {
  const uint16_t zero16 = 0;
  card.pc = std::make_unique<PromptCard>();
  PromptCard &P = *card.pc;
  const uint64_t T = tmax_;
  auto dev = [&](uint64_t bytes) {
    return static_cast<uint8_t *>(rt_->alloc_device(card.dev, std::max<uint64_t>(bytes, 256)));
  };
  auto f32 = [&](uint64_t n) { return reinterpret_cast<float *>(dev(n * 4)); };
  auto u16 = [&](uint64_t n) { return reinterpret_cast<uint16_t *>(dev(n * 2)); };
  auto u32 = [&](uint64_t n) { return reinterpret_cast<uint32_t *>(dev(n * 4)); };
  P.R = f32(T * shape_.hc_dim());
  P.inj[0] = f32(T * shape_.hc);
  P.inj[1] = f32(T * shape_.hc);
  P.lr = f32(T * lri_w(shape_));
  P.rr = f32(T * shape_.hc);
  P.lrb = u16(T * shape_.hc_lr);
  P.x16 = u16(T * shape_.embd);
  P.xb = u16(T * shape_.embd);
  P.ab = f32(T * 2 * card.nvh);
  P.gb = f32(T * 2 * card.nvh);
  const uint64_t ow = std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key);
  P.o16 = u16(T * ow);
  // Region A: the mix (n, nb, a), the experts (xg, hg, yg), or the PLE module (pk, N).
  {
    uint64_t mix = align256(T * shape_.hc_dim() * 2) * 2;
    uint64_t moe = align256(T * shape_.used * shape_.embd * 2) * 2 + align256(T * shape_.used * card.ff * 2);
    uint64_t ple = align256(T * shape_.hc_dim() * 4) * 2;
    P.reg_bytes[0] = std::max({mix, moe, ple});
    uint8_t *r = P.reg[0] = ncards_ == 1
                                ? static_cast<uint8_t *>(rt_->alloc_device_mapped(card.dev, P.reg_bytes[0], P.reg0_cpu))
                                : dev(P.reg_bytes[0]);
    P.a = reinterpret_cast<uint16_t *>(r);
    P.nb = reinterpret_cast<uint16_t *>(r + align256(T * shape_.hc_dim() * 2));
    P.xg = reinterpret_cast<uint16_t *>(r);
    P.yg = reinterpret_cast<uint16_t *>(r + align256(T * shape_.used * shape_.embd * 2));
    P.hg = reinterpret_cast<uint16_t *>(r + 2 * align256(T * shape_.used * shape_.embd * 2));
    P.pk = reinterpret_cast<float *>(r);
    P.N = reinterpret_cast<float *>(r + align256(T * shape_.hc_dim() * 4));
  }
  // Region B: DeltaNet (z, u, raw, and m aliased with gdn_wu, gdn_kt, gdn_gam) or attention (Q, K, V, iq, scores,
  // blocks, bscores, cells).
  {
    // The scores of this card's blocks only, as p_idx_score_xmx writes them: rows nbl apart.
    const uint64_t nbl = (opt_.max_ctx / shape_.idx_block + card.C - 1) / card.C;
    const uint64_t gdn_chunks = (T + 63) / 64 + PROMPT_MAX_RUNS;
    const uint64_t m_bytes = T * card.nch * 4;
    const uint64_t wu_bytes = T * 2 * card.nvh * shape_.gdn_d * 2;
    const uint64_t kt_bytes = (uint64_t)card.nkh * gdn_chunks * shape_.gdn_d * 64 * 2;
    const uint64_t gam_bytes = (uint64_t)card.nvh * gdn_chunks * 128 * 4;
    const uint64_t gdn_live[] = {T * card.nvh * shape_.gdn_d * 4, T * card.nch * 4,
                                 T * card.nvh * shape_.gdn_d * 4};
    const uint64_t wy_bytes = align256(wu_bytes) + align256(kt_bytes) + align256(gam_bytes);
    uint64_t att[] = {T * card.nq * 2 * shape_.att_key * 4, T * card.nkv * shape_.att_key * 4,
                      T * card.nkv * shape_.att_key * 4,
                      T * (shape_.idx_h + 1) * shape_.idx_d * 4, T * nbl * 4, T * shape_.idx_capacity() * 4,
                      T * shape_.idx_capacity() * 4, T * shape_.idx_cells() * 4};
    uint64_t sg = std::max(align256(m_bytes), wy_bytes), sa = 0;
    for (uint64_t b : gdn_live) sg += align256(b);
    for (uint64_t b : att) sa += align256(b);
    P.reg_bytes[1] = std::max(sg, sa);
    if (df_on_ && card.last()) {
      const auto &d = dfc_.shape;
      const uint32_t kv = 2 * (d.kv_heads / card.C) * d.head_dim;
      P.reg_bytes[1] = std::max(P.reg_bytes[1], align256(T * std::max(kv, d.embd) * 4));
      P.df_taps = u16(T * d.feat_dim());
    }
    uint8_t *r = P.reg[1] = dev(P.reg_bytes[1]);
    uint8_t *at = r;
    float **gp[] = {&P.z, &P.u, &P.raw};
    for (int i = 0; i < 3; i++) *gp[i] = reinterpret_cast<float *>(at), at += align256(gdn_live[i]);
    P.z16 = reinterpret_cast<uint16_t *>(P.z);
    P.u16 = reinterpret_cast<uint16_t *>(P.u);
    P.raw16 = reinterpret_cast<uint16_t *>(P.raw);
    P.m = reinterpret_cast<float *>(at);
    P.gdn_wu = reinterpret_cast<uint16_t *>(at);
    P.gdn_kt = reinterpret_cast<uint16_t *>(at + align256(wu_bytes));
    P.gdn_gam = reinterpret_cast<float *>(at + align256(wu_bytes) + align256(kt_bytes));
    at = r;
    void **ap[] = {(void **)&P.Q, (void **)&P.K, (void **)&P.V, (void **)&P.iq, (void **)&P.scores,
                   (void **)&P.blocks, (void **)&P.bscores, (void **)&P.cells};
    for (int i = 0; i < 8; i++) *ap[i] = at, at += align256(att[i]);
  }
  P.ncells = u32(T);
  P.cand = u32(T * shape_.idx_cand());
  if (card.C == 1 || card.p2p) P.cand_peer = u32(T * shape_.idx_cand());
  P.merged = f32(T * 2 * shape_.idx_capacity());
  P.kh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.vh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.apart = f32((uint64_t)PROMPT_MAX_RUNS * PROMPT_SHORT_RUN * card.nq * shape_.att_splits() * (shape_.att_key + 2));
  P.hp = card.nkv * Q_ATT_SLOTS;
  P.qt = u16(T * shape_.att_key * P.hp);
  // The pooled keys split for p_idx_score_xmx (p_idx_ksplit).
  P.ikh = u16((uint64_t)kv_pages_ / card.C * shape_.idx_d);
  P.ikl = u16((uint64_t)kv_pages_ / card.C * shape_.idx_d);
  P.iqh = u16(T * shape_.idx_d * shape_.idx_h);  // and the queries (p_idx_qsplit)
  P.iql = u16(T * shape_.idx_d * shape_.idx_h);
  if (kv_res_) P.kvst = dev((uint64_t)2 * T * card.nkv * shape_.kv_head_bytes());  // p_attn_prep's staging, K then V
  card.up->fill(P.qt, &zero16, 2, T * shape_.att_key * P.hp * 2);
  P.rl = f32(T * (shape_.experts + 1));
  P.ids = reinterpret_cast<int32_t *>(u32(T * shape_.used));
  P.w = f32(T * shape_.used);
  P.cnt = u32(shape_.experts);
  P.base = u32(shape_.experts);
  P.cursor = u32(shape_.experts);
  P.inv = u32(T * shape_.used);
  P.ntiles_c = u32(1);
  P.ntiles_s = u32(1);
  const auto tile_bytes = kernel_layout::route_tiles(uint32_t(T), shape_.used, shape_.experts) * sizeof(MoeTile);
  P.tiles_c = reinterpret_cast<MoeTile *>(dev(tile_bytes));
  P.tiles_s = reinterpret_cast<MoeTile *>(dev(tile_bytes));
  P.shg = f32(T * card.ff);
  P.shu = f32(T * card.ff);
  P.shh = u16(T * card.ff);
  P.s = f32(T * shape_.embd);
  P.part = u16(T * shape_.embd);
  if (card.C == 1 || card.p2p) {
    P.recv[0] = u16(T * shape_.embd);
    P.recv[1] = u16(T * shape_.embd);
  }
  P.ub = u16(T * shape_.embd);
  P.pv = f32(T * shape_.embd);
  P.gates = f32(T * shape_.hc);
  uint64_t w16 = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &L = card.layers[l];
    for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down})
      w16 = std::max<uint64_t>(w16, (uint64_t)m->rows * m->K);
  }
  P.w16 = u16(w16);
  if ((opt_.profile_routing || opt_.adapt_swaps) && card.c == 0) {
    const uint32_t z = 0;
    P.prof = u32(banks_->experts());
    card.up->fill(P.prof, &z, 4, size_t(banks_->experts()) * 4);
    card.up->synchronize();
  }
  const uint32_t zero = 0;
  card.up->fill(P.cnt, &zero, 4, shape_.experts * 4);
  card.up->synchronize();
}

// The staging buffer, the experts' staging maps, and the copy list that streams the experts a chunk of more than
// kFetchRows needs: each held layer's uncached experts into slot (l - card.l0) % 2.
void Model::record_prompt(ze::List &L, Card &card, uint32_t T, uint32_t runs) {
  PromptCard &P = *card.pc;
  const uint32_t c = card.c, C = card.C, dev = card.dev;
  const bool gp2p = card.p2p;
  auto q4 = [&](const char *name) { return kernel(dev, prompt_module_, name); };
  const std::string attn_module = module("attn");
  const PromptPlan *pp = pplan_;
  auto run = [&](uint32_t r) { return pplan_ + 1 + r; };
  auto *runs_p = run(0);
  const uint32_t pstride = ppos_run();
  const float one = 1.0f;
  const uint32_t zero = 0;
  const uint32_t nb_max = opt_.max_ctx / shape_.idx_block;
  const uint32_t mt = kernel_layout::route_tiles(T, shape_.used, shape_.experts);
  // Pack into the idle region: A during DeltaNet and attention, B during the mix, PLE and experts.
  // Dense weights reuse P.w16; BF16 weights pack into the start of the idle region.
  enum Idle { idleA, idleB };
  auto gemm = [&](Idle idle, const uint16_t *W, uint32_t N, uint32_t K, const uint16_t *x, uint32_t ldx, void *y,
                  uint32_t ldy, bool yhalf, uint32_t mode, float scale, ze_event_handle_t sig = nullptr,
                  uint32_t tm = 8, uint32_t tn = 2, uint16_t *y2 = nullptr, uint32_t sg = 4,
                  const uint32_t *nt = nullptr, uint32_t rows = 0, const Mat *m = nullptr) {
    const uint32_t yh = yhalf ? 1 : 0;
    const uint32_t *n = nt ? nt : &pplan_->n;
    if (!rows) rows = T;
    const bool bf16 = !m;
    const auto &arch = lib_->arch(dev);
    const auto pl = scale == 1.0f
                        ? kernel_layout::select_packed_gemm(arch, m != nullptr, N, K, rows, P.reg_bytes[idle], mode)
                        : kernel_layout::PackedGemmLayout{};
    const std::string base_mod = bf16 ? "gemm_bf16" : "gemm_f16";
    if (m) {
      std::string qmod = std::string("qgemm_") + ggml_type_label(m->type);
      for (auto &ch : qmod) ch = (char)std::tolower(ch);
      const uint32_t units = K / 32;
      if (pl.enabled())
        L.launch(kernel(dev, qmod, "dequant_packed"), {m->p, N, m->bpr, units, P.w16, card.grids},
                 (units + 7) / 8, N / 8, 1, 64);
      else
        L.launch(kernel(dev, qmod, "dequant_f16"), {m->p, N, m->bpr, zero, units, P.w16, K, card.grids},
                 (N * units + 63) / 64, 1, 1, 64);
    }
    const uint32_t y2_r1 = y2 ? rows : zero;
    if (pl.enabled()) {
      auto *wp = m ? P.w16 : reinterpret_cast<uint16_t *>(P.reg[idle]);
      auto *xp = P.reg[idle] + pl.weight_bytes;
      auto pack = kernel(dev, base_mod, "pack_gemm");
      if (!m) L.launch(pack, {W, N, K, K, n, zero, 1u, wp}, (K + 127) / 128, (N + 7) / 8, 1, 64);
      for (uint32_t first = 0; first < rows; first += pl.capacity) {
        const uint32_t count = std::min(rows - first, pl.capacity);
        L.launch(pack, {x, count, K, ldx, n, first, zero, xp}, (K + 127) / 128, (count + 7) / 8, 1, 64);
        if (opt_.trace) L.label(base_mod + " packed " + std::to_string(N) + "x" + std::to_string(K));
        L.launch(kernel(dev, base_mod, "gemm_packed"),
                 {wp, xp, N, K, n, first, count, y, ldy, yh, y2, pl.band, zero, y2_r1},
                 (N + 127) / 128, (count + 127) / 128, 1, 128, 1, 1, first + count == rows ? sig : nullptr);
      }
      return;
    }
    const auto gl = kernel_layout::select_gemm(arch, bf16, N, K, rows, tm, tn, sg, false);
    if (opt_.trace) L.label(base_mod + " " + std::to_string(N) + "x" + std::to_string(K));
    L.launch(kernel(dev, gl.module, gl.kernel), {W, N, K, K, x, ldx, n, y, ldy, yh, mode, scale, y2, gl.band, zero, y2_r1},
             gl.groups_n(N), gl.groups_t(rows), 1, gl.local_x, 1, 1, sig);
  };
  auto dense = [&](Idle idle, const Mat &m, const uint16_t *x, uint32_t ldx, void *y, uint32_t ldy, bool yhalf,
                   uint16_t *y2 = nullptr, ze_event_handle_t sig = nullptr) {
    gemm(idle, P.w16, m.rows, m.K, x, ldx, y, ldy, yhalf, 0, 1.0f, sig, 8, 2, y2, 4, nullptr, T, &m);
  };
  PromptCard *peer = C > 1 && gp2p ? group_card(card.g, 1 - c).pc.get() : nullptr;
  const bool split = C > 1 && gp2p && T >= kHcSplitRows;
  const bool fetch = P.stage_slot && T <= fetch_rows() && (cold_ || P.stage_cpu);
  const uint32_t cpu_rows = ncards_ == 1 && fetch && T <= kFetchRows && P.xg_host ? kCpuRows : 0;
  const uint32_t half = T / 2;
  uint32_t r0 = 0, r1 = T;
  const uint32_t *nown = &pplan_->n;
  bool split_active = false;
  auto pex_slot = [&](uint32_t e, uint32_t who) -> uint16_t * {
    return pex_ + ((size_t)(e % 2) * page_classes_ + who) * tmax_ * shape_.embd;
  };
  // next_norm: the norm of the block that follows, done with the combine (p_hc_combine_norm), or null.
  auto exchange = [&](uint32_t l, uint32_t which, const float *inj, const float *next_norm) {
    const uint16_t *p0 = P.part, *p1 = nullptr;
    if (C > 1) {
      const uint32_t e = 2 * l + which;
      const uint16_t *mine = gp2p ? P.recv[e % 2] : pex_slot(e, 1 - c);
      L.wait({(*pevents_)[pev(kEx, e, 1 - c)]});
      p0 = c == 0 ? P.part : mine;
      p1 = c == 0 ? mine : P.part;
    }
    if (next_norm)
      L.launch(q4("p_hc_combine_norm"), {p0, p1, inj, next_norm, pp, P.R, P.rr, P.nb, r0, r1}, shape_.hc, r1 - r0, 1,
               256);
    else
      L.launch(q4("p_hc_combine"), {p0, p1, inj, pp, P.R, r0, r1}, shape_.embd / 64, r1 - r0, 1, 64);
  };
  auto hc_mix = [&](const Layer &Ly, uint32_t i, bool normed, uint32_t block) {
    const uint32_t rows = r1 - r0;
    if (!normed) L.launch(q4("p_hc_norm"), {P.R, Ly.hc_norm[i], pp, P.rr, P.nb, r0, r1}, shape_.hc, rows, 1, 256);
    const uint16_t *nb = P.nb + (size_t)r0 * shape_.hc_dim();
    const uint32_t lrw = lri_w(shape_), lr_cols = shape_.hc_lr + shape_.hc;
    float *lr = P.lr + (size_t)r0 * lrw;
    if (rows >= 1024)
      gemm(idleB, Ly.hc_down[i], lr_cols, shape_.hc_dim(), nb, shape_.hc_dim(), lr, lrw, false, 0, one, nullptr, 4, 2,
           nullptr, (lr_cols + 31) / 32, nown, rows);
    else
      gemm(idleB, Ly.hc_down[i], lr_cols, shape_.hc_dim(), nb, shape_.hc_dim(), lr, lrw, false, 0, one, nullptr, 4, 1,
           nullptr, 4, nown, rows);
    L.launch(q4("p_hc_lr"), {P.lr, lrw, pp, P.lrb, P.inj[i], r0, r1}, (lr_cols + 63) / 64, rows, 1,
             64);
    gemm(idleB, Ly.hc_up[i], shape_.hc_dim(), shape_.hc_lr, P.lrb + (size_t)r0 * shape_.hc_lr, shape_.hc_lr,
         P.a + (size_t)r0 * shape_.hc_dim(), shape_.hc_dim(), true, 0, one, nullptr, 4, 2, nullptr, 4, nown, rows);
    const bool send = r1 - r0 < T;
    L.launch(q4("p_hc_mix"), {P.R, P.rr, Ly.hc_norm[i], P.a, pp, P.x16, P.xb, r0, r1, send ? peer->x16 : nullptr,
                              send ? peer->xb : nullptr},
             shape_.embd / 256, rows, 1, 64, 1, 1, send ? (*pevents_)[pev(kMix, block, c)] : nullptr);
    if (send) L.wait({(*pevents_)[pev(kMix, block, 1 - c)]});
  };

  if (card.first()) {
    L.launch(q4("p_hc_init"), {pembed_, pp, P.R}, shape_.hc_dim() / 64, T, 1, 64);
  } else {
    if (split && card.l0 > 1) {
      r0 = c * half;
      r1 = r0 + half;
      nown = prows_ + c;
      split_active = true;
    }
    prompt_handoff(L, *pevents_, {card.g - 1, c, T, r0, r1, kHcSplitRows, shape_.hc_dim(), false,
                                  P.R, phandoff_host_, {}});
    if (card.last() && df_on_) {
      const size_t rows = std::min<uint64_t>(T, uint64_t(runs) * dfc_.shape.sliding_window);
      L.copy(P.df_taps, pdf_feat_host_, rows * dfc_.shape.feat_dim() * 2);
    }
  }
  uint32_t card_a = 0;
  uint32_t prev_attn_idx[2] = {0, 0};
  for (uint32_t l = card.l0; l < card.l1; l++) {
    Layer &Ly = card.layers[l];
    auto &hl = *host_layers_[l];
    if (l == 1) {  // the PLE module
      L.wait({(*pevents_)[pev(kNgram, 0, 0)]});
      // The rows as bf16, from host memory in one copy: a kernel reading them there is slow.
      L.copy(P.ub, pngram16_, (size_t)T * shape_.embd * 2);
      gemm(idleB, card.ple_k, shape_.hc_dim(), shape_.embd, P.ub, shape_.embd, P.pk, shape_.hc_dim(), false, 0, one);
      gemm(idleB, card.ple_v, shape_.embd, shape_.embd, P.ub, shape_.embd, P.pv, shape_.embd, false, 0, one);
      L.launch(q4("p_ple_gate"), {P.pk, P.R, card.ple_gk, card.ple_gq, pp, P.gates}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_norm"), {P.pv, P.gates, card.ple_gc, pp, P.N}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_conv"), {P.N, P.pv, P.gates, card.ple_conv, card.ple_hist, card.ple_stride, runs_p, P.R},
               shape_.hc_dim() / 64, T, 1, 64);
      L.launch(q4("p_ple_save"), {P.N, card.ple_hist, card.ple_stride, runs_p}, shape_.hc_dim() / 64, 1, runs, 64);
      if (split) {
        r0 = c * half;
        r1 = r0 + half;
        nown = prows_ + c;
        split_active = true;
      }
    }
    hc_mix(Ly, 0, l >= 2 && l > card.l0, 2 * l);
    auto peer_part = [&](uint32_t which) -> uint16_t * {
      if (C <= 1) return nullptr;
      const uint32_t e = 2 * l + which;
      return gp2p ? peer->recv[e % 2] : pex_slot(e, c);
    };
    auto sent = [&](uint32_t which) { return C > 1 ? (*pevents_)[pev(kEx, 2 * l + which, c)] : nullptr; };
    if (!Ly.attn) {
      const uint32_t nch = card.nch, nvo = card.nvh * shape_.gdn_d;
      const bool chunked_wy =
          kernel_layout::select_gdn_prompt(lib_->arch(dev), lib_->has_module(dev, "qwen4exp_gdn_chunk")) ==
          kernel_layout::GdnPromptMode::chunked_wy;
      dense(idleA, Ly.qkv, P.x16, shape_.embd, P.m, nch, false);
      dense(idleA, Ly.z, P.x16, shape_.embd, chunked_wy ? (void *)P.z16 : (void *)P.z, nvo, chunked_wy);
      gemm(idleA, Ly.ab, 2 * card.nvh, shape_.embd, P.xb, shape_.embd, P.ab, 2 * card.nvh, false, 0, one, nullptr, 4,
           1);
      if (!chunked_wy) {
        L.launch(q4("p_gdn_conv"), {P.m, Ly.conv, Ly.conv_state, Ly.conv_stride, nch, runs_p, P.u}, (nch + 63) / 64, T,
                 1, 64);
        L.launch(q4("p_gdn_conv_save"), {P.m, Ly.conv_state, Ly.conv_stride, nch, runs_p}, (nch + 63) / 64, 1, runs,
                 64);
        L.launch(q4("p_gdn_l2norm"), {P.u, nch, pp}, 2 * card.nkh, T, 1, shape_.gdn_d);
        L.launch(q4("p_gdn_gates"), {P.ab, Ly.A, Ly.dt, card.nvh, pp, P.gb}, 1, T, 1, 64);
        L.launch(kernel(dev, "qwen4exp_gdn", "p_gdn_recur"),
                 {P.u, nch, P.gb, Ly.S, Ly.S_stride, card.nkh, card.nvh, runs_p, P.raw},
                 card.nvh * (shape_.gdn_d / Q_GDN_PROMPT_COLS), 1, runs, Q_GDN_PROMPT_GR * Q_GDN_PROMPT_COLS);
        L.launch(q4("p_gdn_out"), {P.raw, P.z, Ly.ssm_norm, card.nvh, pp, P.o16}, card.nvh, T, 1, shape_.gdn_d);
      } else {
        const uint32_t chunks = (T + 63) / 64;
        const uint32_t max_chunks = chunks + PROMPT_MAX_RUNS;
        const uint64_t wu_stride = T;
        L.launch(kernel(dev, "qwen4exp_gdn_chunk", "p_gdn_conv_norm_f16"),
                 {P.m, Ly.conv, Ly.conv_state, Ly.conv_stride, card.nkh, card.nvh, runs_p, P.u16},
                 2 * card.nkh + card.nvh, chunks, runs, 64);
        L.launch(q4("p_gdn_conv_save"), {P.m, Ly.conv_state, Ly.conv_stride, nch, runs_p}, (nch + 63) / 64, 1, runs,
                 64);
        L.launch(q4("p_gdn_gates"), {P.ab, Ly.A, Ly.dt, card.nvh, pp, P.gb}, 1, T, 1, 64);
        L.launch(kernel(dev, "qwen4exp_gdn_chunk", "p_gdn_wy_prep"),
                 {P.u16, nch, P.gb, card.nkh, card.nvh, runs_p, P.gdn_wu, wu_stride, P.gdn_kt, P.gdn_gam, max_chunks},
                 card.nvh, chunks, runs, 128);
        L.launch(kernel(dev, "qwen4exp_gdn_chunk", "p_gdn_state_recur"),
                 {P.u16, nch, P.gdn_wu, wu_stride, Ly.S, Ly.S_stride, card.nkh, card.nvh, runs_p, P.raw16, P.gdn_kt,
                  P.gdn_gam, max_chunks},
                 card.nvh, shape_.gdn_d / 32, runs, 64);
        L.launch(kernel(dev, "qwen4exp_gdn_chunk", "p_gdn_intra_out"),
                 {P.u16, nch, P.gb, P.gdn_wu, wu_stride, card.nkh, card.nvh, runs_p, P.raw16, P.z16, Ly.ssm_norm,
                  P.o16},
                 card.nvh, chunks, runs, 64);
      }
      dense(idleA, Ly.out, P.o16, nvo, P.part, shape_.embd, true, peer_part(0), sent(0));
    } else {
      const uint32_t nqo = card.nq * shape_.att_key;
      dense(idleA, Ly.q, P.x16, shape_.embd, P.Q, card.nq * 2 * shape_.att_key, false);
      dense(idleA, Ly.k, P.x16, shape_.embd, P.K, card.nkv * shape_.att_key, false);
      dense(idleA, Ly.v, P.x16, shape_.embd, P.V, card.nkv * shape_.att_key, false);
      gemm(idleA, Ly.idx_w, (shape_.idx_h + 1) * shape_.idx_d, shape_.embd, P.xb, shape_.embd, P.iq,
           (shape_.idx_h + 1) * shape_.idx_d, false, 0, one);
      L.launch(q4("p_attn_prep"), {P.Q, P.K, P.V, Ly.qn, Ly.kn, card.nq, card.nkv, Ly.kc, Ly.vc, card.ptab, npp_,
                                   runs_p, ppos_, pstride, P.qt, P.hp, kv_res_ ? P.kvst : nullptr,
                                   kv_res_ ? P.kvst + (uint64_t)T * card.nkv * shape_.kv_head_bytes() : nullptr,
                                   Ly.where, yarn_fs_, yarn_low_, yarn_high_},
               card.nq + card.nkv, T, 1, shape_.att_key);
      if (kv_res_) {
        if (kv_staged_) {
          if (card_a >= 2) L.wait({(*pevents_)[pev(kKvFlushDone, prev_attn_idx[card_a % 2], c)]});
          L.copy(p_kv_flush_host_[dev][card_a % 2], P.kvst, (uint64_t)2 * T * card.nkv * shape_.kv_head_bytes(),
                 (*pevents_)[pev(kKvFlushReady, Ly.idx, c)]);
          prev_attn_idx[card_a % 2] = Ly.idx;
          card_a++;
        } else {
          L.launch(q4("p_kv_flush"), {P.kvst, P.kvst + (uint64_t)T * card.nkv * shape_.kv_head_bytes(), Ly.khost,
                                      Ly.vhost, card.ptab, npp_, card.nkv, runs_p}, (T + 15) / 16, 1, 1, 256);
        }
      }
      const uint32_t nbl = (nb_max + C - 1) / C;
      L.launch(q4("p_idx_prep"),
               {P.iq, Ly.iqn, Ly.raw, card.ptab, npp_, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
               shape_.idx_h + 1, T, 1, shape_.idx_d);
      L.launch(q4("p_idx_pool"),
               {Ly.raw, card.ptab, npp_, Ly.ikn, Ly.pooled, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
               T / shape_.idx_block + 1, 1, runs, shape_.idx_d);
      L.launch(q4("p_idx_ksplit"), {Ly.pooled, card.ptab, npp_, nbl, runs_p, P.ikh, P.ikl, c, C}, nbl, 1, runs,
               shape_.idx_d);
      L.launch(q4("p_idx_qsplit"), {P.iq, P.iqh, P.iql}, T, 1, 1, shape_.idx_d);
      L.launch(kernel(dev, attn_module, "p_idx_score_xmx"),
               {P.iqh, P.iql, P.ikh, P.ikl, card.ptab, npp_, nbl, runs_p, P.scores, c, C}, (nbl + kIdxXmxBlocks - 1) / kIdxXmxBlocks,
               (T + kIdxXmxRows - 1) / kIdxXmxRows, runs, 16 * kIdxXmxSg);
      L.launch(q4("p_idx_cand"), {P.scores, nbl, runs_p, P.blocks, P.bscores, P.cand, c, C}, T, 1, 1, 1024);
      const uint32_t *c0 = P.cand, *c1 = nullptr;
      if (C > 1) {
        uint32_t *dst = gp2p ? peer->cand_peer : picand_ + (size_t)c * tmax_ * shape_.idx_cand();
        const uint32_t *other = gp2p ? P.cand_peer : picand_ + (size_t)(1 - c) * tmax_ * shape_.idx_cand();
        L.copy(dst, P.cand, (size_t)T * shape_.idx_cand() * 4, (*pevents_)[pev(kIdx, Ly.idx, c)]);
        L.wait({(*pevents_)[pev(kIdx, Ly.idx, 1 - c)]});
        c0 = c == 0 ? P.cand : other;
        c1 = c == 0 ? other : P.cand;
      }
      L.launch(q4("p_idx_merge"),
               {c0, c1, runs_p, P.merged, P.blocks, P.bscores, P.cells, P.ncells}, T, 1, 1, 1024);
      if (kv_staged_) {
        L.launch(q4("p_short_pack"),
                 {P.cells, P.ncells, runs_p, p_short_cells_[dev], p_short_ncells_[dev]},
                 runs * PROMPT_SHORT_RUN, 1, 1, 256, 1, 1, (*pevents_)[pev(kKvShortCells, Ly.idx, c)]);
        L.wait({(*pevents_)[pev(kKvShortReady, Ly.idx, c)]});
        L.launch(kernel(dev, attn_module, "p_attn_rows_staged"),
                 {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart,
                  p_short_k_[dev], p_short_v_[dev]},
                 card.nkv, runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
      } else {
        L.launch(kernel(dev, attn_module, "p_attn_rows"),
                 {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart, Ly.khost,
                  Ly.vhost},
                 card.nkv,
                 runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
      }
      L.launch(kernel(dev, attn_module, "p_attn_rows_merge"), {P.Q, card.nq, P.ncells, runs_p, P.apart, P.o16},
               card.nq, runs * PROMPT_SHORT_RUN, 1, shape_.att_key);
      const auto pa = kernel_layout::select_prompt_attn(lib_->arch(dev), card.nq, P.hp, kAttXmxSubGroups);
      for (uint32_t r = 0; r < runs; r++) {
        if (kv_staged_) {
          L.launch(q4("p_kv16_new"),
                   {P.kvst, P.kvst + (uint64_t)T * card.nkv * shape_.kv_head_bytes(), card.nkv, run(r), P.kh, P.vh},
                   (2 * card.nkv * shape_.att_key / 32 + 63) / 64, std::min<uint32_t>(T, kKv16Groups), 1, 64);
          for (uint32_t ti = 0; ti < kv_tiles_; ti++) {
            const uint32_t tile_start = ti * kKvTileTokens, tile_cap = kKvTileTokens;
            L.wait({(*pevents_)[pev_kv_tile(false, Ly.idx, r, ti, c)]});
            L.launch(q4("p_kv16_tile"),
                     {p_kv_tile_k_[dev][ti % 2], p_kv_tile_v_[dev][ti % 2], card.nkv, run(r), tile_start,
                      tile_cap, P.kh, P.vh},
                     1, std::min<uint32_t>(kKvTileTokens / KV_PAGE_CELLS, 2048u), 1, 64, 1, 1,
                     (*pevents_)[pev_kv_tile(true, Ly.idx, r, ti, c)]);
          }
        } else {
          L.launch(q4("p_kv16"), {Ly.kc, Ly.vc, card.ptab, npp_, card.nkv, run(r), P.kh, P.vh, Ly.khost, Ly.vhost},
                   1, kKv16Groups, 1, 64);
        }
        L.launch(kernel(dev, attn_module, "p_attn_xmx"),
                 {P.qt, P.Q, P.kh, P.vh, card.nq, P.hp, card.nkv, P.cells, P.ncells, run(r), P.o16}, 1,
                 (T + pa.rows_per_wg - 1) / pa.rows_per_wg, 1, pa.local_x);
      }
      dense(idleA, Ly.o, P.o16, nqo, P.part, shape_.embd, true, peer_part(0), sent(0));
    }
    exchange(l, 0, P.inj[0], Ly.hc_norm[1]);

    // The MoE block.
    hc_mix(Ly, 1, true, 2 * l + 1);
    gemm(idleB, Ly.router, shape_.experts + 1, shape_.embd, P.xb, shape_.embd, P.rl, shape_.experts + 1, false, 0,
         one);
    L.launch(q4("p_router"), {P.rl, pp, P.ids, P.w, shape_.experts}, (T + 3) / 4, 1, 1, 128);
    const uint32_t nasg = T * shape_.used;
    L.launch(q4("p_moe_count"), {P.ids, pp, P.cnt}, (nasg + 63) / 64, 1, 1, 64);
    if (fetch)
      L.copy(P.routed + banks_->offsets()[l], P.cnt, banks_->target()[l].experts * 4, (*pevents_)[pev(kRouted, l, c)]);
    L.launch(q4("p_moe_scan"), {P.cnt, Ly.slot_map, P.stage_map[l], P.base, P.cursor, P.tiles_c, P.ntiles_c,
                                P.tiles_s, P.ntiles_s, P.prof ? P.prof + banks_->offsets()[l] : nullptr,
                                cpu_rows, shape_.experts},
             1, 1, 1, MOE_SCAN_WG);
    L.launch(q4("p_moe_fill"), {P.ids, pp, P.base, P.cursor, P.inv}, (nasg + 63) / 64, 1, 1, 64);
    const uint32_t xsig = quant_pairs_sigma(Ly.gu_type), hsig = quant_pairs_sigma(Ly.down_type);
    L.launch(q4("p_moe_scatter"), {P.x16, P.inv, pp, xsig, P.xg}, 1, T, 1, shape_.embd / 8);
    if (cpu_rows) L.copy(P.xg_host, P.xg, nasg * shape_.embd * 2, (*pevents_)[pev(kXg, l, c)]);
    const uint32_t gbpr = shape_.embd / quant_block_values(Ly.gu_type), dqk = quant_block_values(Ly.down_type);
    std::string gm = std::string("qgemm_") + ggml_type_label(Ly.gu_type), dm = std::string("qgemm_") +
                                                                                ggml_type_label(Ly.down_type);
    for (auto &ch : gm) ch = (char)std::tolower(ch);
    for (auto &ch : dm) ch = (char)std::tolower(ch);
    const uint32_t E = shape_.embd, ff = card.ff;
    uint8_t *stage = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    if (Ly.cache) {
      const auto gu = kernel_layout::select_qgemm_gate_up(lib_->arch(dev), Ly.gu_type, ff, E, false, lib_->spirv(dev),
                                                          lib_->has_module(dev, gm + "_wide"));
      L.launch(kernel(dev, gu.module, "moe_gate_up_t"),
               {Ly.cache, Ly.slot_bytes, P.tiles_c, P.ntiles_c, ff, gbpr, Ly.up_off, P.xg, E, E, P.hg, hsig, card.grids},
               ff / gu.wg, mt, 1, gu.wg);
      uint32_t dbpr = ff / dqk;
      L.launch(kernel(dev, dm, "moe_down_t"), {Ly.cache, Ly.slot_bytes, Ly.down_off, P.tiles_c, P.ntiles_c, E, dbpr,
                                               zero, P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    dense(idleB, Ly.sh_gate, P.x16, shape_.embd, P.shg, ff, false);
    dense(idleB, Ly.sh_up, P.x16, shape_.embd, P.shu, ff, false);
    L.launch(q4("p_swiglu"), {P.shg, P.shu, ff, pp, P.shh}, (ff + 63) / 64, T, 1, 64);
    dense(idleB, Ly.sh_down, P.shh, ff, P.s, shape_.embd, false);
    if (P.stage_slot) L.wait({(*pevents_)[pev(kStaged, l, c)]});
    if (cpu_rows) L.wait({(*pevents_)[pev(kCpu, l, c)]});
    if (!hl.pieces.empty()) {
      const auto gu = kernel_layout::select_qgemm_gate_up(lib_->arch(dev), Ly.gu_type, ff, E, true, lib_->spirv(dev),
                                                          lib_->has_module(dev, gm + "_file_wide"));
      L.launch(kernel(dev, gu.module, "moe_gate_up_t"),
               {stage, hl.stg_bytes, P.tiles_s, P.ntiles_s, ff, gbpr, hl.stg_up_off, P.xg, E, E, P.hg, hsig, card.grids},
               ff / gu.wg, mt, 1, gu.wg);
      const bool part = hl.down_parts > 1;
      uint32_t dbpr = (part ? ff : shape_.ff) / dqk, b0 = part ? 0 : c * ff / dqk;
      L.launch(kernel(dev, dm + "_file", "moe_down_t"), {stage, hl.stg_bytes, hl.stg_down_off, P.tiles_s, P.ntiles_s,
                                                         E, dbpr, b0, P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    if (P.stage_slot) L.signal((*pevents_)[pev(kFree, l, c)]);
    L.launch(q4("p_moe_combine"), {P.yg, P.inv, P.w, P.s, P.rl, pp, P.part, peer_part(1), shape_.experts},
             shape_.embd / 128, T, 1, 64, 1, 1, sent(1));
    exchange(l, 1, P.inj[1], l >= 1 && l + 1 < card.l1 ? card.layers[l + 1].hc_norm[0] : nullptr);
    // A split residual lives only on the owner. Mirror its captured channels before the head exchanges rows.
    for (uint32_t k = 0; df_on_ && k < dfc_.shape.layers; k++) {
      if (l != dfc_.targets[k] || (!card.last() && !split_active && c)) continue;
      auto *dst = card.last() ? P.df_taps : pdf_feat_host_;
      auto *mirror = card.last() && split_active ? peer->df_taps : nullptr;
      L.launch(kernel(dev, df_module_, "p_df_feat"),
               {P.R, runs_p, k, r0, r1, dfprompt_ + 1, dst, mirror, dfc_.shape.feat_dim()},
               shape_.embd / 64, std::min<uint32_t>(T, dfc_.shape.sliding_window), runs, 64);
    }
  }
  if (!card.last()) {
    std::array<float *, 2> targets{};
    for (uint32_t j = 0; j < group_width(card.g + 1); j++) targets[j] = group_card(card.g + 1, j).pc->R;
    prompt_handoff(L, *pevents_, {card.g, c, T, r0, r1, kHcSplitRows, shape_.hc_dim(), true,
                                  P.R, phandoff_host_, targets});
  } else {
    if (split_active) {  // each run's rows the head and the draft layer read, on both cards of the last group
      L.launch(q4("p_hc_share"), {P.R, runs_p, r0, r1, peer->R}, shape_.hc_dim() / 64, STEP_MAX_RUN, runs, 64, 1, 1,
               (*pevents_)[pev(kLast, 0, c)]);
      L.wait({(*pevents_)[pev(kLast, 0, 1 - c)]});
    }
    // Each run's last row's head, as in the decode step: run r's in row r.
    L.launch(q4("p_take_last"), {P.R, runs_p, card.R}, shape_.hc_dim() / 64, 1, runs, 64);
    record_head(L, card, head_plan_, runs);
    if (df_on_) {
      const shared::DflashRecorder recorder{*lib_, dfc_.shape, df_module_, dev, c, C, opt_.trace};
      const uint32_t rows = std::min<uint64_t>(T, uint64_t(runs) * dfc_.shape.sliding_window);
      recorder.prompt(L, *card.df, dfprompt_, rows, P.df_taps, reinterpret_cast<float *>(P.reg[1]), P.xb);
    }
  }
}

}  // namespace engine::qwen4exp
