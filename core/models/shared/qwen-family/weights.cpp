// Shard the Qwen weights and allocate each card's state, including the routed expert cache.
#include "models/shared/qwen-family/migration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "load/runs.h"
#include "models/shared/fixed_cache.h"
#include "models/shared/qwen-family/expert_budget.h"
#include "models/shared/qwen-family/packed_weights.h"

namespace engine::qwen_family {

using namespace detail;

template <class T>
T *Runtime::upload(Card &card, const void *src, size_t bytes) {
  auto *p = static_cast<T *>(rt_->alloc_device(card.dev, bytes));
  if (src) {
    card.up->copy(p, src, bytes);
    card.up->synchronize();
  }
  return p;
}
// Also used by prompt.cpp and mtp.cpp.
template int32_t *Runtime::upload<int32_t>(Card &, const void *, size_t);
template uint32_t *Runtime::upload<uint32_t>(Card &, const void *, size_t);
template uint16_t *Runtime::upload<uint16_t>(Card &, const void *, size_t);
template uint8_t *Runtime::upload<uint8_t>(Card &, const void *, size_t);
template float *Runtime::upload<float>(Card &, const void *, size_t);
template StepPlan *Runtime::upload<StepPlan>(Card &, const void *, size_t);

// A card's share of a weight: the given row ranges, and within each row the given ranges of values (all of the row
// when empty), in that order, in the runs layout (raw rows for BF16, F16 and F32). A range of values starts and ends
// on the type's block edges.
Runtime::Mat Runtime::mat(Card &card, const GgufTensor &t, const Ranges &rows, const Ranges &cols) {
  Mat m;
  m.type = t.type;
  uint64_t qk = quant_block_values(t.type);
  uint64_t bpr_full = t.shape[0] / qk;
  Ranges bc = cols.empty() ? Ranges{{0, bpr_full}} : Ranges{};
  for (auto &c : cols) {
    if (c.first % qk || c.second % qk)
      throw std::runtime_error(t.name + ": a column range does not fall on " + ggml_type_label(t.type) + " blocks");
    bc.push_back({c.first / qk, c.second / qk});
  }
  uint64_t nb = 0, nr = 0;
  for (auto &r : bc) nb += r.second;
  for (auto &r : rows) nr += r.second;
  m.rows = (uint32_t)nr;
  m.bpr = (uint32_t)nb;
  m.K = (uint32_t)(nb * qk);
  m.layout = preferred_weight_layout(lib_->arch(card.dev), t.type, WeightRole::dense);
  std::vector<SliceSpec> specs;
  if (cols.empty()) {
    for (auto &rr : rows) specs.push_back({t.data, t.row_bytes(), rr.first, rr.second, 0, bpr_full});
  } else {
    for (auto &rr : rows)
      for (uint64_t r = rr.first; r < rr.first + rr.second; r++)
        for (auto &c : bc) specs.push_back({t.data, t.row_bytes(), r, 1, c.first, c.second});
  }
  std::vector<uint8_t> buf(packed_weight_bytes(m.layout, t.type, nr, m.K));
  pack_weight(m.layout, t.type, specs, nr, m.K, buf.data());
  m.p = upload<uint8_t>(card, buf.data(), buf.size());
  return m;
}

void Runtime::load_card(Card &card, Transition *tx) {
  const bool packed_projections = shape_.projections == Projections::packed;
  const uint32_t C = card.C, c = card.c;
  const Group &group = groups_[card.g];
  const auto keys = shared::rank_range(shape_.gdn_kh, C, c, group.key_cut);
  const auto hidden = shared::rank_range(shape_.ff, C, c, group.ff_cut);
  card.kh0 = keys.first;
  card.nkh = keys.size;
  card.nvh = card.nkh * (shape_.gdn_vh / shape_.gdn_kh);
  card.nch = 2 * card.nkh * shape_.gdn_d + card.nvh * shape_.gdn_d;
  card.nq = shape_.att_h / C;
  card.nkv = shape_.att_kv / C;
  card.ff = hidden.size;
  card.ff0 = hidden.first;
  if (card.last()) {
    const auto head = shared::rank_range(shape_.vocab, C, c, group.head_cut);
    card.vocab_n = head.size;
    card.vocab0 = head.first;
  }
  const uint32_t kh0 = card.kh0, q0 = c * card.nq, kv0 = c * card.nkv, f0 = card.ff0;
  const uint32_t S = opt_.slots;

  card.grids = upload<uint8_t>(card, codebooks().data(), QGRID_BYTES);
  auto f32 = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    if (t.type == QT_F32) return upload<float>(card, t.data, t.bytes);
    if (t.type != QT_F16 && (!packed_projections || t.type != QT_BF16))
      throw std::runtime_error(name + " is " + ggml_type_label(t.type) + "; the engine reads it as F32");
    std::vector<float> f(t.elements());
    ggml_get_type_traits((ggml_type)t.type)->to_float(t.data, f.data(), (int64_t)f.size());
    return upload<float>(card, f.data(), f.size() * sizeof(float));
  };
  // A tensor the kernels take as BF16, as BF16 values from the type the file stores it in. A file may store one in
  // another type (blk.1.ple_key is Q2_0 in the Q2_0 file; Unsloth's UD-IQ4_XS has Q8_0 and F32 ones). F32 values are
  // rounded to BF16, exactly when their low 16 bits are zero (f32_inexact counts the others); a quantised type is
  // widened by ggml and rounded (a Q8_0 value can need 18 bits of significand, BF16 keeps 8).
  uint64_t f32_values = 0, f32_inexact = 0;
  auto bf16_values = [&](const GgufTensor &t) {
    std::vector<uint16_t> b(t.elements());
    if (t.type == QT_BF16) {
      std::memcpy(b.data(), t.data, t.bytes);
    } else if (t.type == QT_F32) {
      for (size_t i = 0; i < b.size(); i++) {
        uint32_t u;
        float f;
        std::memcpy(&u, t.data + 4 * i, 4);
        std::memcpy(&f, &u, 4);
        f32_inexact += (u & 0xffffu) != 0;
        b[i] = bf16_bits(f);
      }
      f32_values += b.size();
    } else {
      if (quant_block_bytes(t.type) == 0)
        throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the engine cannot read it as BF16");
      std::vector<float> f(b.size());
      ggml_get_type_traits((ggml_type)t.type)->to_float(t.data, f.data(), (int64_t)f.size());
      for (size_t i = 0; i < f.size(); i++) b[i] = bf16_bits(f[i]);
    }
    return b;
  };
  auto up16 = [&](const std::vector<uint16_t> &v) { return upload<uint16_t>(card, v.data(), v.size() * 2); };
  auto bf16 = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    if (t.type == QT_BF16) return upload<uint16_t>(card, t.data, t.bytes);
    return up16(bf16_values(t));
  };
  // Two tensors' BF16 values one after the other, in one upload.
  auto bf16_pair = [&](const std::string &a, const std::string &b) {
    std::vector<uint16_t> v = bf16_values(src(a)), w = bf16_values(src(b));
    v.insert(v.end(), w.begin(), w.end());
    return up16(v);
  };
  // The hyper-connections' up projections, rows reordered from stream-major (s * embd + i) to value-major
  // (i * 4 + s), so the 4 streams of a value sit in 4 neighbouring rows: the prompt path sums them inside its product
  // (gemm_hcmix), and the decode step's hc_mix reads them so.
  auto hc_up_rows = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    const std::vector<uint16_t> w = bf16_values(t);
    const uint64_t K = t.shape[0];
    const uint32_t hc = shape_.hc, E = shape_.embd;
    std::vector<uint16_t> v(w.size());
    for (uint32_t st = 0; st < hc; st++)
      for (uint32_t i = 0; i < E; i++)
        std::memcpy(&v[((uint64_t)i * hc + st) * K], &w[((uint64_t)st * E + i) * K], K * 2);
    return up16(v);
  };
  auto gather_f32 = [&](const std::string &name, const Ranges &idx, uint32_t width) {
    const GgufTensor &t = src(name);
    if (t.type != QT_F32)
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the engine reads it as F32");
    const float *src = reinterpret_cast<const float *>(t.data);
    std::vector<float> v;
    for (auto &r : idx)
      for (uint64_t i = r.first; i < r.first + r.second; i++)
        v.insert(v.end(), src + i * width, src + (i + 1) * width);
    return upload<float>(card, v.data(), v.size() * 4);
  };

  // The GDN heads of this card: key heads [kh0, kh0 + nkh), value heads kh + gdn_kh j, j-major.
  Ranges vh, qkv_rows, z_rows;
  for (uint32_t j = 0; j < shape_.gdn_vh / shape_.gdn_kh; j++) vh.push_back({shape_.gdn_kh * j + kh0, card.nkh});
  qkv_rows.push_back({shape_.gdn_d * kh0, shape_.gdn_d * card.nkh});
  qkv_rows.push_back({shape_.gdn_kh * shape_.gdn_d + shape_.gdn_d * kh0, shape_.gdn_d * card.nkh});
  for (auto &r : vh)
    qkv_rows.push_back({2 * shape_.gdn_kh * shape_.gdn_d + shape_.gdn_d * r.first, shape_.gdn_d * r.second});
  for (auto &r : vh) z_rows.push_back({shape_.gdn_d * r.first, shape_.gdn_d * r.second});

  uint32_t gi = 0, ai = 0;
  card.layers.resize(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    Layer &L = card.layers[l];
    L.attn = shape_.attn(l);
    L.idx = L.attn ? ai++ : gi++;
    if (!card.holds(l)) continue;
    if (tx) tx->layer(card, l);
    else {
      const char *hn[2][4] = {{"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
                              {"hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"}};
      for (int i = 0; i < 2; i++) {
        L.hc_norm[i] = f32(blk(l, hn[i][0]));
        const std::string packed = blk(l, i == 0 ? "hc_attn_down_inject.weight" : "hc_ffn_down_inject.weight");
        if (const auto *t = packed_projections ? gguf_.find(packed) : nullptr) {
          check_matrix(*t, shape_.hc_dim(), shape_.hc_lr + shape_.hc);
          L.hc_down[i] = bf16(packed);
        } else {
          L.hc_down[i] = bf16_pair(blk(l, hn[i][1]), blk(l, hn[i][3]));
        }
        L.hc_up[i] = hc_up_rows(blk(l, hn[i][2]));
      }
    }
    if (!L.attn) {
      if (!tx) {
        auto pair = [&](const char *packed, const char *a, const char *b, uint32_t na, uint32_t nb) {
          const std::string name = blk(l, packed);
          if (packed_projections && gguf_.find(name)) return split_weights(src(name), shape_.embd, na, nb);
          return std::array<GgufTensor, 2>{src(blk(l, a)), src(blk(l, b))};
        };
        const uint32_t conv = 2 * shape_.gdn_kh * shape_.gdn_d + shape_.gdn_inner;
        const auto qz = pair("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", conv, shape_.gdn_inner);
        L.qkv = mat(card, qz[0], qkv_rows);
        L.z = mat(card, qz[1], z_rows);
        L.out = mat(card, src(blk(l, "ssm_out.weight")), {{0, shape_.embd}}, z_rows);
        {
          std::vector<uint16_t> v;
          const auto ba = pair("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
                               shape_.gdn_vh, shape_.gdn_vh);
          for (const unsigned i : {1u, 0u}) {  // The kernel takes alpha before beta.
            const auto &t = ba[i];
            const std::vector<uint16_t> w = bf16_values(t);
            const uint64_t K = t.shape[0];
            for (auto &r : vh) v.insert(v.end(), w.begin() + r.first * K, w.begin() + (r.first + r.second) * K);
          }
          L.ab = up16(v);
        }
        // The convolution channels follow the QKV rows.
        L.conv = gather_f32(blk(l, "ssm_conv1d.weight"), qkv_rows, shape_.gdn_conv);
        L.A = gather_f32(blk(l, "ssm_a"), vh, 1);
        L.dt = gather_f32(blk(l, "ssm_dt.bias"), vh, 1);
        L.ssm_norm = f32(blk(l, "ssm_norm.weight"));
      }
      L.conv_stride = (uint64_t)(shape_.gdn_conv - 1) * card.nch;  // the conv's history: its kernel less one row
      L.S_stride = (uint64_t)card.nvh * shape_.gdn_d * shape_.gdn_d;
      L.conv_state = upload<float>(card, nullptr, S * L.conv_stride * 4);
      L.wu = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * card.nch * 4);
      L.wgb = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * 2 * card.nvh * 4);
      L.wm = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * card.nch * 4);
      L.S = upload<float>(card, nullptr, S * L.S_stride * 4);
    } else {
      if (!tx) {
        L.q = mat(card, src(blk(l, "attn_q.weight")), {{2 * shape_.att_key * q0, 2 * shape_.att_key * card.nq}});
        L.k = mat(card, src(blk(l, "attn_k.weight")), {{shape_.att_key * kv0, shape_.att_key * card.nkv}});
        L.v = mat(card, src(blk(l, "attn_v.weight")), {{shape_.att_key * kv0, shape_.att_key * card.nkv}});
        L.o = mat(card, src(blk(l, "attn_output.weight")), {{0, shape_.embd}},
                  {{shape_.att_key * q0, shape_.att_key * card.nq}});
        L.qn = f32(blk(l, "attn_q_norm.weight"));
        L.kn = f32(blk(l, "attn_k_norm.weight"));
        L.iqn = f32(blk(l, "indexer.q_norm.weight"));
        L.ikn = f32(blk(l, "indexer.k_norm.weight"));
        L.idx_w = bf16_pair(blk(l, "indexer.q_proj.weight"), blk(l, "indexer.k_proj.weight"));
      }
      // The pool of pages (layout.h); the indexer's keys of this card's pages only (split by position: DESIGN.md,
      // section 4).
      const uint64_t cells = (uint64_t)kv_pages_ * KV_PAGE_CELLS, own = (uint64_t)kv_pages_ / C;
      const uint64_t page_bytes = (uint64_t)KV_PAGE_CELLS * card.nkv * shape_.kv_head_bytes();
      if (kv_res_) {
        // Streamed (ADR-0008 item 3): kc and vc hold a ring of up to kv_res_ pages, backed as the ring grows where the
        // pool shares the cards' memory (kv_share.cpp), from a part that holds the claims of a step of STEP_MAX_RUN
        // rows at least (a wider step runs where the ring holds its claims: step_fits); the host copies, allocated
        // once, hold every page.
        uint32_t R0 = kv_res_;
        if (share_) {
          const uint32_t x = 4 * L.idx, floor = STEP_MAX_RUN * kvs_row_claims(shape_) + 1;
          L.kc = kv_region(card, x, page_bytes, 1, kv_res_, floor);
          L.vc = kv_region(card, x + 1, page_bytes, 1, kv_res_, floor);
          R0 = kv_pages_of(x, 0);
        } else {
          L.kc = upload<uint8_t>(card, nullptr, kv_res_ * page_bytes);
          L.vc = upload<uint8_t>(card, nullptr, kv_res_ * page_bytes);
        }
        ring_level_ = ring_level_ ? std::min(ring_level_, R0) : R0;
        std::vector<uint32_t> none(std::max<size_t>(kv_pages_, kv_res_), KV_NO_PAGE), zero(none.size(), 0);
        L.where = upload<uint32_t>(card, none.data(), (size_t)kv_pages_ * 4);
        L.spage = upload<uint32_t>(card, none.data(), (size_t)kv_res_ * 4);
        L.ref = upload<uint32_t>(card, zero.data(), (size_t)kv_res_ * 4);
        L.mark = upload<uint32_t>(card, zero.data(), (size_t)kv_pages_ * 4);
        // kst: {hand, epoch, misses, 0, R}. The epoch starts at 1 so the first step's (2) takes a 0 stamp as free,
        // not as referenced last step (CLOCK's second chance), which would leave it no victim.
        std::array<uint32_t, 8> kst0{0, 1, 0, 0, R0, 0, 0, 0};
        L.kst = upload<uint32_t>(card, kst0.data(), 32);
        L.miss = upload<uint32_t>(card, nullptr, (size_t)2 * kvs_max_miss(shape_) * 4);
      }
      if (share_) {  // backed as pages come into use (kv_share.cpp)
        const uint32_t x = 4 * L.idx;
        if (!kv_res_) {
          L.kc = kv_region(card, x, page_bytes, 1);
          L.vc = kv_region(card, x + 1, page_bytes, 1);
        }
        L.raw = kv_region(card, x + 2, KV_PAGE_CELLS * shape_.idx_key_bytes(), C);
        L.pooled = reinterpret_cast<float *>(kv_region(card, x + 3, shape_.idx_d * 4, C));
      } else {
        if (!kv_res_) {
          L.kc = upload<uint8_t>(card, nullptr, cells * card.nkv * shape_.kv_head_bytes());
          L.vc = upload<uint8_t>(card, nullptr, cells * card.nkv * shape_.kv_head_bytes());
        }
        L.raw = upload<uint8_t>(card, nullptr, own * KV_PAGE_CELLS * shape_.idx_key_bytes());
        L.pooled = upload<float>(card, nullptr, own * shape_.idx_d * 4);
      }
    }
    if (!tx) {
      L.router = bf16_pair(blk(l, "ffn_gate_inp.weight"), blk(l, "ffn_gate_inp_shexp.weight"));
      L.sh_gate = mat(card, src(blk(l, "ffn_gate_shexp.weight")), {{f0, card.ff}});
      L.sh_up = mat(card, src(blk(l, "ffn_up_shexp.weight")), {{f0, card.ff}});
      L.sh_down = mat(card, src(blk(l, "ffn_down_shexp.weight")), {{0, shape_.embd}}, {{f0, card.ff}});
      unstage();
    }
  }

  if (tx) tx->output(card);
  else {
    if (card.last()) {
      card.out_norm = f32("output_hc_norm.weight");
      card.out_down = bf16("output_hc_down.weight");
      card.out_up = hc_up_rows("output_hc_up.weight");
      card.head = mat(card, src("output.weight"), {{card.vocab0, card.vocab_n}});
    }
    if (card.holds(1)) {
      card.ple_k = bf16("blk.1.ple_key.weight");
      card.ple_v = bf16("blk.1.ple_value.weight");
      card.ple_gk = f32("blk.1.ple_norm_key.weight");
      card.ple_gq = f32("blk.1.ple_norm_query.weight");
      card.ple_gc = f32("blk.1.ple_norm_conv.weight");
      card.ple_conv = f32("blk.1.ple_conv1d.weight");
    }
  }
  if (card.dev == 0 && f32_values)
    std::fprintf(stderr, "engine: F32 tensors read as BF16: %llu of %llu values rounded\n",
                 (unsigned long long)f32_inexact, (unsigned long long)f32_values);
  {
    // Each slot's own run of pages while they fit in the pool; page 0 past it, until set_pages.
    std::vector<uint32_t> t((size_t)S * npp_);
    for (size_t i = 0; i < t.size(); i++) t[i] = i < kv_pages_ ? (uint32_t)i : 0;
    if (card.dev == 0) ptab_host_ = t;
    card.ptab = upload<uint32_t>(card, t.data(), t.size() * 4);
  }
  if (card.holds(1)) {
    card.ple_stride = (uint64_t)shape_.ple_hist() * shape_.hc_dim();
    card.ple_hist = upload<float>(card, nullptr, S * card.ple_stride * 4);
  }
  unstage();

  // The decode step's buffers, for STEP_MAX_ROWS rows.
  constexpr size_t W = STEP_MAX_ROWS;
  auto fbuf = [&](size_t n) { return upload<float>(card, nullptr, W * n * 4); };
  // The indexer's scores of this card's blocks (idx_score's row stride), the attention's parts and the head's
  // logits are used in turn: the scores until a layer's candidates are taken, the parts in that layer's attention
  // after them, the logits after the last layer, in the draft layer's pass and the MTP pass alike. They share one
  // buffer, so the step's rows past 8 take less of the room the expert cache has.
  const size_t nbl = (opt_.max_ctx / shape_.idx_block + C - 1) / C;
  const size_t att_row = (size_t)card.nq * shape_.att_splits() * (shape_.att_key + 2);  // attn_split's parts
  float *turns = fbuf(std::max({nbl, att_row, (size_t)card.vocab_n}));
  load_exchanges(card);
  card.n = fbuf(shape_.hc_dim());
  card.plan = upload<StepPlan>(card, nullptr, sizeof(StepPlan));
  card.xb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.hc_dim() * 2);
  card.lrb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.hc_lr * 2);
  card.xbf16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.embd * 2);
  card.ngb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.embd * 2);
  card.lr = fbuf(shape_.hc_lr + shape_.hc);  // low-rank values, then one inject value per stream
  card.a = fbuf(shape_.hc_dim());
  // the inject values are this + shape_.hc_lr (the down product writes both)
  card.inj[0] = fbuf(shape_.hc_lr + shape_.hc);
  card.inj[1] = fbuf(shape_.hc_lr + shape_.hc);
  card.x = fbuf(shape_.embd);
  card.m = fbuf(card.nch);
  card.z = fbuf(card.nvh * shape_.gdn_d);
  card.ab = fbuf(2 * card.nvh);
  card.gb = fbuf(2 * card.nvh);
  card.u = fbuf(card.nch);
  card.o = fbuf(std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key));
  card.Q = fbuf(card.nq * 2 * shape_.att_key);
  card.Kt = fbuf(card.nkv * shape_.att_key);
  card.Vt = fbuf(card.nkv * shape_.att_key);
  card.idxq = fbuf(shape_.idx_h * shape_.idx_d + shape_.idx_d);
  card.scores = turns;
  card.bscores = fbuf(shape_.idx_capacity());
  card.att = turns;
  card.blocks = upload<uint32_t>(card, nullptr, W * shape_.idx_capacity() * 4);
  card.cells = upload<uint32_t>(card, nullptr, W * shape_.idx_cells() * 4);
  card.ncells = upload<uint32_t>(card, nullptr, W * 4);
  card.rl = fbuf(std::max(shape_.experts, mtp_shape_ ? mtp_shape_->experts : 0u) + 1);  // the main layers' routers and the draft layer's
  card.w = fbuf(shape_.used);
  card.ids = upload<int32_t>(card, nullptr, W * shape_.used * 4);
  card.merged = fbuf(2 * shape_.idx_capacity());
  card.icand = upload<uint32_t>(card, nullptr, W * shape_.idx_cand() * 4);
  card.slots = upload<int32_t>(card, nullptr, W * shape_.used * 4);
  card.nmiss = upload<uint32_t>(card, nullptr, shape_.layers * W * 4);
  card.groups = reinterpret_cast<MoeGroup *>(upload<uint8_t>(card, nullptr, W * shape_.used * sizeof(MoeGroup)));
  card.ngroups = upload<uint32_t>(card, nullptr, 4);
  // The MTP layer reuses these buffers and may have a wider local projection.
  const uint32_t ff = card.last() && mtp_shape_ ? std::max(card.ff, mtp_split_.ff) : card.ff;
  card.h = fbuf((size_t)shape_.used * ff);
  card.y = fbuf((size_t)shape_.used * shape_.embd);
  card.shg = fbuf(ff);
  card.shu = fbuf(ff);
  card.shh = fbuf(ff);
  card.s = fbuf(shape_.embd);
  card.pk = fbuf(shape_.hc_dim());
  card.pv = fbuf(shape_.embd);
  card.gates = fbuf(shape_.hc);
  card.N = fbuf(shape_.hc_dim());
  card.logits = turns;
  card.xa8 = upload<uint8_t>(card, nullptr, W * a8_bytes(shape_.embd));
  card.oa8 = upload<uint8_t>(card, nullptr, W * a8_bytes(std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key)));
  card.ha8 = upload<uint8_t>(card, nullptr, W * shape_.used * a8_bytes(ff));
  card.sha8 = upload<uint8_t>(card, nullptr, W * a8_bytes(ff));
  card.yo = fbuf(shape_.embd);
}

void Runtime::load_exchanges(Card &card) {
  // A later group receives the residuals from its predecessor. The two ranks of each
  // pair also write partial sums directly into one another's exchange buffers.
  auto rows = [&](size_t width) {
    return static_cast<float *>(rt_->alloc_usm(card.dev, width * STEP_MAX_ROWS * sizeof(float)));
  };
  card.R = rows(shape_.hc_dim());
  if (card.C > 1 && card.p2p) card.xp = rows(2 * card.C * shape_.embd);
}

// Both ranks use the same slot IDs. Slot and staging sizes depend on the local projection.
void Runtime::load_experts(bool first, Transition *tx) {
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const uint32_t g = layer_group_[l], width = group_width(g);
    auto &hl = *host_layers_[l];
    hl.cache_layout(width, groups_[g].ff_cut);
    for (uint32_t r = 0; r < width; ++r)
      static_cast<qwen_family::ExpertCache &>(group_card(g, r).layers[l]) = hl.slices[r].layout;
  }
  const uint32_t ng = ngroups();
  std::vector<uint64_t> budget(ncards_);
  for (auto &card : cards_) {
    const uint64_t total = card_vram_[card->dev];
    const auto b = rt_->binding(card->dev);
    uint64_t end = align256(b.used);
    for (uint32_t l = card->l0; l < card->l1; ++l)
      end += (tmax_ ? 2 : 1) * align256(banks_->target()[l].experts * sizeof(int32_t));
    const uint64_t maps = shared::vm_cdiv(end, b.page) * b.page - b.backed;
    const uint64_t used = rt_->device_bytes(card->dev) + maps;
    const uint64_t free = total > used + opt_.reserve_bytes ? total - used - opt_.reserve_bytes : 0;
    info_.expert_budget[card->dev] = free;
    budget[card->dev] = free;
  }
  std::vector<uint64_t> profile;
  if (tx && !opt_.adapt_swaps) {
    // A fixed cache of a given size always takes the same IDs, even after a change in capacity.
    profile.assign(tx->source.use_.begin(), tx->source.use_.end());
  } else if (tx) {
    // Prefer resident IDs over disk, and keep the hot part of each cache when its budget shrinks.
    profile.resize(banks_->experts());
    for (uint32_t l = 0; l < shape_.layers; ++l) {
      const auto &src = *tx->source.host_layers_[l];
      for (uint32_t e = 0; e < src.bank.experts; ++e) {
        const auto i = banks_->offsets()[l] + e;
        const uint64_t tier = src.slot_of[e] >= 0 ? 2 : src.arena[e] ? 1 : 0;
        profile[i] = (tier << 32) + uint32_t(std::min<double>(UINT32_MAX, 1024.0 * tx->source.use_[i]));
      }
    }
  } else if (first && !opt_.routing_profile && default_profile_)
    profile = read_routing_profile(ze::build_path(default_profile_), *banks_, true);
  else if (first && opt_.routing_profile && !opt_.routing_profile->empty())
    profile = qwen_family::read_routing_profile(*opt_.routing_profile, *banks_);
  std::vector<uint32_t> count(shape_.layers, 0);
  if (share_) {
    // After a sleep, each layer's cached experts in slots 0 .. count - 1, in their order before it.
    for (uint32_t l = 0; !first && l < shape_.layers; l++) {
      HostLayer &hl = *host_layers_[l];
      std::vector<std::pair<int32_t, uint32_t>> by;
      for (uint32_t e = 0; e < hl.slot_of.size(); e++)
        if (hl.slot_of[e] >= 0) by.push_back({hl.slot_of[e], e});
      std::sort(by.begin(), by.end());
      for (uint32_t i = 0; i < by.size(); i++) hl.slot_of[by[i].second] = (int32_t)i;
      count[l] = (uint32_t)by.size();
    }
    share_cards(first, budget, count, tx);
  } else {
    if (first) group_floor_.assign(ng, 0);
    for (uint32_t g = 0; g < ng; g++) {
      const auto &group = groups_[g];
      std::array<ExpertBudget, 2> sizing{};
      for (uint32_t r = 0; r < group.w; ++r) {
        const auto &card = group_card(g, r);
        uint64_t per_set = 0, stage = 0;
        for (uint32_t l = group.l0; l < group.l1; l++) {
          per_set += card.layers[l].slot_bytes;
          stage = std::max(stage, card.layers[l].slot_bytes);
        }
        sizing[r] = {shape_.experts, per_set, tmax_ ? stage : 0, card.vc ? vision_.stage_slot() : 0, blk_};
        if (!first && sizing[r].required(group_floor_[g]) > budget[card.dev])
          throw std::runtime_error("the cards no longer have room for the experts they cached before the sleep");
      }
      auto &n = group_floor_[g];
      if (first) {
        // A lower count can enlarge staging without freeing a page. Check both ranks at the common count.
        int limit = opt_.experts_per_layer;
        do {
          n = sizing[0].fit(budget[group_card(g, 0).dev], limit);
          if (group.w == 1) break;
          limit = int(sizing[1].fit(budget[group_card(g, 1).dev], int(n)));
        } while (n != uint32_t(limit));
      }
      std::fill(count.begin() + group.l0, count.begin() + group.l1, n);
    }
    nslots_cached_ = *std::min_element(group_floor_.begin(), group_floor_.end());
    for (auto &c : cards_) {
      uint64_t bytes = 0;
      for (uint32_t l = c->l0; l < c->l1; ++l) bytes += count[l] * c->layers[l].slot_bytes;
      if (!bytes) continue;
      shared::FixedCache slab;
      slab.reserve(*rt_, c->dev, bytes, blk_);
      c->cache.resize(shape_.layers);
      for (uint32_t l = c->l0; l < c->l1; ++l) {
        auto &bank = c->cache[l];
        bank = slab.take(count[l] * c->layers[l].slot_bytes);
        c->layers[l].cache = bank.va;
        if (!tx) shared::FixedCache::map(*rt_, c->dev, bank, blk_);
      }
    }
  }

  if (first && !opt_.host_experts.empty()) {
    if (tx && tx->source.cold_) cold_ = tx->source.cold_;
    else cold_ = qwen_family::disk_tier(gguf_, opt_.host_experts, host_layers_, ncards_, disk_files_);
    // A disk error can then release every waiting list without relying on a GPU polling timeout.
    host_poll_ = false;
  }
  if (tx) tx->arena(count);
  std::vector<qwen_family::ExpertLayer> layers;
  for (uint32_t l = 0; l < shape_.layers; l++) {
    if (first) {
      const auto &bank = banks_->target()[l];
      const qwen_family::ExpertPlacement placement{
          count[l], cold_ ? opt_.host_experts[l] : bank.experts, share_ ? bank.experts - cache_slots(l, 0) : 0};
      std::span<const uint64_t> row;
      if (!profile.empty()) row = banks_->range(l).row(std::span<const uint64_t>(profile));
      std::span<float> rank;
      if (!tx && !opt_.adapt_swaps && !row.empty()) rank = banks_->range(l).row(std::span(use_));
      auto piece = [&](uint64_t payload) {
        info_.arena_bytes += payload;
        return tx ? tx->piece(align256(payload)) : arena_piece(align256(payload));
      };
      qwen_family::place_experts(*host_layers_[l], placement, row, piece, rank);
    }
    auto &layer = layers.emplace_back(host_layers_[l].get(), count[l], std::vector<qwen_family::ExpertRank>{});
    const uint32_t g = layer_group_[l];
    for (uint32_t r = 0; r < group_width(g); r++) {
      Card &card = group_card(g, r);
      Layer &L = card.layers[l];
      L.slot_map = upload<int32_t>(card, layer.host->slot_of.data(), banks_->target()[l].experts * 4);
      layer.ranks.push_back({&L, card.up.get()});
    }
  }
  if (tx) tx->experts();
  else qwen_family::pack_experts(*reader_, *pool_, gguf_, layers, page_classes_, first);
}

}  // namespace engine::qwen_family
