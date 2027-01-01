// Prompt scratch lifetimes and matrix products common to the Qwen command lists.
#include "models/shared/qwen-family/prompt_products.h"
#include "models/shared/qwen-family/prompt_events.h"
#include "models/shared/scratch_layout.h"

#include <algorithm>

namespace engine::qwen_family {

using namespace detail;

// The low-rank and inject products occupy one row, padded to a multiple of 16 floats.
static uint32_t lri_w(const Shape &s) { return (s.hc_lr + s.hc + 15) / 16 * 16; }

void Runtime::load_prompt(Card &card, const Vision &contract) {
  const auto &layout = prompt_layout_;
  const bool reuse = df_on_ && layout.reuse_ple;
  const uint16_t zero16 = 0;
  if (!card.pc) card.pc = std::make_unique<PromptCard>();
  PromptCard &P = *card.pc;
  const uint64_t T = tmax_;
  auto dev = [&](uint64_t bytes) {
    auto *p = static_cast<uint8_t *>(rt_->alloc_usm(card.dev, std::max<uint64_t>(bytes, 256)));
    P.workspace.push_back(p);
    return p;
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
  // Region A: the mix (a, nb), the experts (xg, yg, hg), or the PLE module (pk, N).
  {
    const auto ff = std::max(card.ff, shape_.ff - card.ff);
    auto region = [&](uint8_t *base) {
      shared::ScratchLayout L(base);
      L.overlay(
          [&](auto &s) {
            s.take(P.a, T * shape_.hc_dim());
            s.take(P.nb, T * shape_.hc_dim());
          },
          [&](auto &s) {
            s.take(P.xg, T * shape_.used * shape_.embd);
            s.take(P.yg, T * shape_.used * shape_.embd);
            s.take(P.hg, T * shape_.used * ff);
          },
          [&](auto &s) {
            s.take(P.pk, T * shape_.hc_dim());
            s.take(P.N, T * shape_.hc_dim());
          });
      return L.bytes();
    };
    P.reg_bytes[0] = region(nullptr);
    P.reg[0] = ncards_ == 1
                   ? static_cast<uint8_t *>(rt_->alloc_device_mapped(card.dev, P.reg_bytes[0], P.reg0_cpu))
                   : dev(P.reg_bytes[0]);
    region(P.reg[0]);
  }
  // Region B alternates between DeltaNet and attention. Use the same layout to size and bind it.
  const uint64_t nbl = (opt_.max_ctx / shape_.idx_block + card.C - 1) / card.C;
  const uint64_t kv = uint64_t(opt_.max_ctx) * card.nkv * shape_.att_key;
  auto region = [&](uint8_t *base) {
    shared::ScratchLayout L(base);
    L.overlay(
        [&](auto &s) {
          const uint64_t values = T * card.nvh * shape_.gdn_d;
          if (!layout.chunked_gdn) s.take(P.m, T * card.nch);
          s.take(P.z, values);
          s.take(P.u, T * card.nch);
          s.take(P.raw, values);
          if (layout.chunked_gdn) {
            // The WY transform starts after the convolution has released m.
            const uint64_t chunks = (T + 63) / 64 + PROMPT_MAX_RUNS;
            s.overlay(
                [&](auto &b) { b.take(P.m, T * card.nch); },
                [&](auto &b) {
                  b.take(P.gdn_wu, 2 * values);
                  b.take(P.gdn_kt, card.nkh * chunks * shape_.gdn_d * 64);
                  b.take(P.gdn_gam, card.nvh * chunks * 128);
                });
          }
        },
        [&](auto &s) {
          s.take(P.Q, T * card.nq * 2 * shape_.att_key);
          s.take(P.K, T * card.nkv * shape_.att_key);
          s.take(P.V, T * card.nkv * shape_.att_key);
          s.take(P.iq, T * (shape_.idx_h + 1) * shape_.idx_d);
          // p_idx_cand finishes reading scores before any long run converts K and V.
          s.overlay(
              [&](auto &b) { b.take(P.scores, T * nbl); },
              [&](auto &b) {
                b.take(P.kh, kv);
                b.take(P.vh, kv);
              });
          s.take(P.blocks, T * shape_.idx_capacity());
          s.take(P.bscores, T * shape_.idx_capacity());
          s.take(P.cells, T * shape_.idx_cells());
        });
    return L.bytes();
  };
  P.reg_bytes[1] = region(nullptr);
  if (df_on_ && card.last()) {
    const auto &d = dfc_.shape;
    const uint32_t kv = 2 * (d.kv_heads / card.C) * d.head_dim;
    P.reg_bytes[1] = std::max(P.reg_bytes[1], align256(T * std::max(kv, d.embd) * 4));
    if (!reuse) P.df_taps = u16(T * d.feat_dim());
  }
  // Requests already rendered or queued used the capacity advertised at open.
  // Reuse the new prompt buffers; only a shortfall on a vision rank needs space.
  if (!card.g && contract.limit())
    P.reg_bytes[1] = std::max(P.reg_bytes[1], contract.second_region_bytes(card.C, P.reg_bytes[0]));
  P.reg[1] = dev(P.reg_bytes[1]);
  region(P.reg[1]);
  if (layout.chunked_gdn) {
    P.z16 = reinterpret_cast<uint16_t *>(P.z);
    P.u16 = reinterpret_cast<uint16_t *>(P.u);
    P.raw16 = reinterpret_cast<uint16_t *>(P.raw);
  }
  P.ncells = u32(T);
  P.cand = u32(T * shape_.idx_cand());
  if (card.C == 1 || card.p2p) P.cand_peer = u32(T * shape_.idx_cand());
  P.merged = f32(T * 2 * shape_.idx_capacity());
  P.apart = f32((uint64_t)PROMPT_MAX_RUNS * PROMPT_SHORT_RUN * card.nq * shape_.att_splits() * (shape_.att_key + 2));
  P.hp = card.nkv * layout.att_slots;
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
  // The shared expert runs after attention or DeltaNet releases region B.
  P.s = reuse ? P.m : f32(T * shape_.embd);
  P.part = u16(T * shape_.embd);
  if (card.C == 1 || card.p2p) {
    P.recv[0] = u16(T * shape_.embd);
    P.recv[1] = u16(T * shape_.embd);
  }
  // Before the first tap, PLE needs a BF16 vector and an FP32 vector in the same space.
  const uint32_t taps = reuse && card.last() ? dfc_.shape.feat_dim() : 0;
  P.ub = u16(T * (reuse ? std::max(3u * shape_.embd, taps) : shape_.embd));
  P.pv = reuse ? reinterpret_cast<float *>(P.ub + T * shape_.embd) : f32(T * shape_.embd);
  P.gates = f32(T * shape_.hc);
  uint64_t w16 = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &L = card.layers[l];
    for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down})
      w16 = std::max<uint64_t>(w16, (uint64_t)m->rows * m->K);
  }
  P.w16 = u16(w16);
  const uint32_t zero = 0;
  if (!P.prof && (opt_.profile_routing || opt_.adapt_swaps) && card.c == 0) {
    P.prof = static_cast<uint32_t *>(rt_->alloc_device(card.dev, banks_->experts() * sizeof(uint32_t)));
    card.up->fill(P.prof, &zero, 4, size_t(banks_->experts()) * 4);
  }
  card.up->fill(P.cnt, &zero, 4, shape_.experts * 4);
  card.up->synchronize();
}

void Runtime::PromptGemm::operator()(Idle idle, Weight w, const uint16_t *x, Output out, uint32_t tm, uint32_t tn,
                                     uint32_t sg, const uint32_t *count, uint32_t rows) const {
  PromptCard &P = *card.pc;
  const Mat *m = w.quant;
  const uint16_t *W = m ? P.w16 : w.data;
  const uint32_t N = w.n, K = w.k, dev = card.dev;
  const uint32_t *n = count ? count : &model.pplan_->n;
  if (!rows) rows = width;
  const uint32_t ldy = out.stride ? out.stride : N;
  const uint32_t yh = out.half ? 1 : 0;
  const uint32_t first_peer = out.peer ? out.first : 0;
  const uint32_t last_peer = out.peer ? std::min(out.last, rows) : 0;
  const auto &arch = model.lib_->arch(dev);
  auto *scratch = P.reg[idle];
  uint64_t available = P.reg_bytes[idle];
  // The shared expert may write the prefix of region B while the product uses the rest for packing.
  if (out.data == scratch) {
    const uint64_t used = std::min(available, align256(uint64_t(width) * model.shape_.embd * 4));
    available -= used;
    scratch += used;
  }
  const auto pl = kernel_layout::select_packed_gemm(arch, m != nullptr, N, K, rows, available);
  const std::string base = m ? "gemm_f16" : "gemm_bf16";
  if (m) {
    const auto qmod = model_ops::qgemm_module(m->type);
    const uint32_t units = K / 32;
    if (pl.enabled())
      list.launch(model.kernel(dev, qmod, "dequant_packed"), {m->p, N, m->bpr, units, P.w16, card.grids},
                  (units + 7) / 8, N / 8, 1, 64);
    else
      list.launch(model.kernel(dev, qmod, "dequant_f16"), {m->p, N, m->bpr, 0u, units, P.w16, K, card.grids},
                  (N * units + 63) / 64, 1, 1, 64);
  }
  auto label = [&] {
    if (model.opt_.trace)
      list.label(base + (pl.enabled() ? " packed " : " ") + std::to_string(N) + "x" + std::to_string(K));
  };
  if (pl.enabled()) {
    auto *wp = m ? P.w16 : reinterpret_cast<uint16_t *>(scratch);
    auto *xp = scratch + pl.weight_bytes;
    auto pack = model.kernel(dev, base, "pack_gemm");
    if (!m) list.launch(pack, {W, N, K, K, n, 0u, 1u, wp}, (K + 127) / 128, (N + 7) / 8, 1, 64);
    for (uint32_t first = 0; first < rows; first += pl.capacity) {
      const uint32_t take = std::min(rows - first, pl.capacity);
      list.launch(pack, {x, take, K, K, n, first, 0u, xp}, (K + 127) / 128, (take + 7) / 8, 1, 64);
      label();
      list.launch(model.kernel(dev, base, "gemm_packed"),
                  {wp, xp, N, K, n, first, take, out.data, ldy, yh, out.peer, pl.band, first_peer, last_peer},
                  (N + 127) / 128, (take + 127) / 128, 1, 128, 1, 1, first + take == rows ? out.signal : nullptr);
    }
    return;
  }
  const auto gl = kernel_layout::select_gemm(arch, !m, N, K, tm, tn, sg);
  label();
  list.launch(model.kernel(dev, gl.module, gl.kernel),
              {W, N, K, K, x, K, n, out.data, ldy, yh, 0u, 1.0f, out.peer, gl.band, first_peer, last_peer},
              gl.groups_n(N), gl.groups_t(rows), 1, gl.local_x, 1, 1, out.signal);
}

// The preceding residual combine may already have normalized these rows.
void Runtime::PromptGemm::mix(const Layer &layer, uint32_t pass, bool normed, uint32_t block, uint32_t r0,
                              uint32_t r1, const uint32_t *count, PromptCard *peer) const {
  using namespace prompt_events;
  const auto &s = model.shape_;
  auto q4 = [&](const char *name) { return model.kernel(card.dev, model.prompt_module_, name); };
  auto &P = *card.pc;
  const auto *pp = model.pplan_;
  const uint32_t rows = r1 - r0, lrw = lri_w(s), cols = s.hc_lr + s.hc;
  if (!normed) list.launch(q4("p_hc_norm"), {P.R, layer.hc_norm[pass], pp, P.rr, P.nb, r0, r1}, s.hc, rows, 1, 256);
  // A long run covers all low-rank and inject columns in one group (docs/measurements/MEASUREMENTS.md).
  const bool wide = rows >= 1024;
  (*this)(idleB, {layer.hc_down[pass], cols, s.hc_dim()}, P.nb + size_t(r0) * s.hc_dim(),
          {P.lr + size_t(r0) * lrw, lrw}, 4, wide ? 2 : 1, wide ? (cols + 31) / 32 : 4, count, rows);
  list.launch(q4("p_hc_lr"), {P.lr, lrw, pp, P.lrb, P.inj[pass], r0, r1}, (cols + 63) / 64, rows, 1, 64);
  (*this)(idleB, {layer.hc_up[pass], s.hc_dim(), s.hc_lr}, P.lrb + size_t(r0) * s.hc_lr,
          P.a + size_t(r0) * s.hc_dim(), 4, 2, 4, count, rows);
  const bool send = rows < width;
  list.launch(q4("p_hc_mix"), {P.R, P.rr, layer.hc_norm[pass], P.a, pp, P.x16, P.xb, r0, r1,
                               send ? peer->x16 : nullptr, send ? peer->xb : nullptr},
              s.embd / 256, rows, 1, 64, 1, 1, send ? (*model.pevents_)[model.pev(kMix, block, card.c)] : nullptr);
  if (send) list.wait({(*model.pevents_)[model.pev(kMix, block, 1 - card.c)]});
}

}  // namespace engine::qwen_family
