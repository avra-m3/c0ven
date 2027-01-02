// Recorded DFlash 2 projections and transformer layers. Model-specific launch sequences may bypass this recorder.
#include "models/shared/dflash_record.h"

#include "models/shared/decode_exchange.h"
#include "models/shared/kernel_layout.h"

namespace engine::shared {

DflashHostBuffers::DflashHostBuffers(ze::Runtime &rt, const DflashShape &shape, uint32_t width, uint32_t top,
                                     Input input, bool peer)
    : cards(width), k(top), context_event(cards > 1 ? 2 * shape.layers : 0), embed_event(context_event + 1),
      events(rt, (embed_event + (cards > 1 && input == Input::sharded)) * cards) {
  shape.validate_cards(cards);
  ctx = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
  block = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
  *ctx = {};
  *block = {};
  const size_t rows = cards * STEP_MAX_ROWS, batch = size_t(STEP_MAX_ROWS) * shape.embd;
  indices = static_cast<uint32_t *>(rt.alloc_host(rows * k * sizeof(uint32_t)));
  counts = static_cast<uint32_t *>(rt.alloc_host(rows * sizeof(uint32_t)));
  values = static_cast<float *>(rt.alloc_host(rows * k * sizeof(float)));
  if (input == Input::host || cards > 1) embed = static_cast<float *>(rt.alloc_host(batch * sizeof(float)));
  if (cards > 1 && !peer)
    staged = static_cast<float *>(rt.alloc_host(2 * shape.layers * cards * batch * sizeof(float)));
}

void DflashHostBuffers::prepare(bool empty) {
  for (uint32_t i = 0; i < events.size(); ++i) ZE_CHECK(zeEventHostReset(events[i]));
  if (empty)
    for (uint32_t c = 0; c < cards; ++c) ZE_CHECK(zeEventHostSignal(ready(c)));
}

// Submitted lists form a suffix. Only missing block senders need host signals;
// each context fence is local to a card that submitted its context first.
void DflashHostBuffers::cancel(std::span<ze::List *> contexts, std::span<ze::List *> blocks) noexcept {
  if (ze::queue_stuck()) return;
  try {
    if (!blocks.empty())
      for (uint32_t i = 0; i < events.size(); ++i)
        if (i / cards != context_event && i % cards < cards - blocks.size()) ZE_CHECK(zeEventHostSignal(events[i]));
    for (auto *q : blocks) q->synchronize();
    for (auto *q : contexts) q->synchronize();
  } catch (...) {
    ze::mark_stuck();
  }
}

void DflashRecorder::record(ze::List &L, DflashCardBuffers &D, uint32_t W, bool block,
                            ze::EventPool &events, float *staged, float *local, float *remote) const {
  const uint32_t c = card, C = cards, E = shape.embd;
  const uint32_t splits = shape.splits(), attn_heads = shape.tile_heads();
  if (shape.layers != std::size(D.layers) || C > 2 || c >= C || !attn_heads || D.nq % attn_heads)
    throw std::invalid_argument("incompatible DFlash 2 recorder geometry");
  auto df = [&](const char *name) { return lib.get(device, module, name); };
  auto common = [&](const char *name) { return lib.get(device, W <= STEP_NARROW_ROWS ? "common_r8" : "common", name); };
  const uint32_t zero = 0, nq = D.nq, nkv = D.nkv, qd = nq * shape.head_dim, kd = nkv * shape.head_dim;
  const float one = 1.0f;
  DraftPlan *pl = block ? D.bplan : D.cplan;
  const uint32_t *nrows = &pl->nrows;
  uint16_t *no_yb = nullptr;
  auto bf16mv = [&](const uint16_t *Wt, uint32_t rows, uint32_t K, const uint16_t *xb, float *y,
                    ze_event_handle_t signal = nullptr) {
    const auto mv = kernel_layout::select_mv_xmx(lib.arch(device), rows, K, K % 64 ? 2u : 4u);
    if (trace) L.label(std::string(mv.entry) + " " + std::to_string(rows) + "x" + std::to_string(K));
    L.launch(common(mv.entry), {Wt, rows, K, K, xb, nrows, y, rows, zero, one, rows, mv.ksplit, no_yb},
             mv.groups_n(rows), 1, 1, mv.local_x, 1, 1, signal);
  };
  if (!block) {
    // The context: fc and its norm, then each layer's keys and values of it (the layers' inputs never see it).
    bf16mv(D.fc, E, shape.feat_dim(), D.feat, D.ctx);
    float *no_out = nullptr;
    L.launch(df("df_norm"), {D.ctx, D.hnorm, nrows, no_out, D.ctxb, E, shape.rms_norm_eps}, W, 1, 1, 256);
    const float *no_q = nullptr;
    float *no_qout = nullptr;
    const uint32_t kvd = 2 * kd;
    for (uint32_t l = 0; l < shape.layers; l++) {
      auto &Ly = D.layers[l];
      bf16mv(Ly.qkv + (size_t)qd * E, kvd, E, D.ctxb, D.qkv);  // k and v
      L.launch(df("df_prep"), {no_q, D.qkv, D.qkv + kd, kvd, no_qout, Ly.qn, Ly.kn, zero, nkv, Ly.rk, Ly.rv, pl,
                                nullptr, shape.ring_len(), shape.rope_base, shape.rms_norm_eps},
               nkv, W, 1, shape.head_dim);
    }
    return;
  }
  if (local || remote ? !local || !remote || C != 2 : C > 1 && !staged)
    throw std::invalid_argument("incompatible DFlash 2 exchange buffers");
  const DecodeGroup group{c, C};
  const size_t stride = (size_t)STEP_MAX_ROWS * E;
  uint32_t x = 0;
  auto project = [&](const uint16_t *weight, uint32_t k, const uint16_t *input, const float *base) {
    auto ready = C > 1 ? events[x * C + c] : nullptr;
    // The convolution scratch is free once the input to the projection is ready.
    const auto p = local ? group.peer(local, remote, x % 2, stride, ready)
                         : group.staged(D.xc, staged, x * C * stride, stride, ready);
    bf16mv(weight, E, k, input, p.output, p.signal());
    p.publish(L, (size_t)W * E);
    if (C > 1) L.wait({events[x * C + (1 - c)]});
    L.launch(df("df_finish"), {p.rows, C, D.dyn, base, pl, D.h, shape.conv_group_size}, E / 64, W, 1, 64);
    x++;
  };
  const uint32_t qkvd = qd + 2 * kd;
  for (uint32_t l = 0; l < shape.layers; l++) {
    auto &Ly = D.layers[l];
    // Attention: the norm, the convolution before it, q k v, the queries and keys normed and turned, the block's
    // keys and values into the ring, attention over the ring, o; then the convolution after it.
    L.launch(df("df_norm"), {D.h, Ly.in_norm, nrows, D.x, D.xb, E, shape.rms_norm_eps}, W, 1, 1, 256);
    bf16mv(Ly.akp, shape.kp_dim(), E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.abase, pl, D.xc, D.xcb, shape.conv_group_size}, E / 64, W, 1, 64);
    bf16mv(Ly.qkv, qkvd, E, D.xcb, D.qkv);
    L.launch(df("df_prep"), {D.qkv, D.qkv + qd, D.qkv + qd + kd, qkvd, D.q, Ly.qn, Ly.kn, nq, nkv,
                              Ly.rk, Ly.rv, pl, nullptr, shape.ring_len(), shape.rope_base, shape.rms_norm_eps},
             nq + nkv, W, 1, shape.head_dim);
    L.launch(df("df_attn"), {D.q, Ly.rk, Ly.rv, nq, nkv, pl, D.part}, nq / attn_heads, W, splits, shape.head_dim);
    L.launch(df("df_merge"), {nq, pl, D.part, D.o, D.ob, splits}, nq, W, 1, shape.head_dim);
    project(Ly.o, qd, D.ob, Ly.abase);
    // The MLP, between its own convolutions.
    L.launch(df("df_norm"), {D.h, Ly.post_norm, nrows, D.x, D.xb, E, shape.rms_norm_eps}, W, 1, 1, 256);
    bf16mv(Ly.mkp, shape.kp_dim(), E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.mbase, pl, D.xc, D.xcb, shape.conv_group_size}, E / 64, W, 1, 64);
    bf16mv(Ly.gu, 2 * D.ff, E, D.xcb, D.gu);
    L.launch(df("df_swiglu"), {D.gu, D.ff, pl, D.gub}, (D.ff + 63) / 64, W, 1, 64);
    project(Ly.down, D.ff, D.gub, Ly.mbase);
  }
  L.launch(df("df_norm_head"), {D.h, D.norm, pl, D.hn, E, shape.rms_norm_eps}, W, 1, 1, 256);
  if (D.projection) {
    // Context has finished. Its E-wide scratch holds the narrower projected rows.
    const uint32_t rank = shape.selector_rank;
    L.launch(common("to_bf16_rows"), {D.hn, E, E, &pl->nhead, D.xb}, E / 64, W, 1, 64);
    const auto proj = kernel_layout::select_mv_xmx(lib.arch(device), rank, E, 4u);
    L.launch(common(proj.entry), {D.projection, rank, E, E, D.xb, &pl->nhead, D.ctx, rank, zero, one,
                                  rank, proj.ksplit, no_yb}, proj.groups_n(rank), 1, 1, proj.local_x);
    L.copy(D.projected, D.ctx, size_t(W) * rank * sizeof(float));
  }
}

void DflashRecorder::prompt(ze::List &L, DflashCardBuffers &D, const PromptPlan *packed, uint32_t rows,
                             const uint16_t *features, float *scratch, uint16_t *normalized) const {
  const auto *count = &packed->n;
  const uint32_t E = shape.embd, kd = D.nkv * shape.head_dim, qd = D.nq * shape.head_dim;
  auto product = [&](const uint16_t *w, uint32_t n, uint32_t k, const uint16_t *x, uint32_t tn) {
    const auto gl = kernel_layout::select_gemm(lib.arch(device), true, n, k, 4, tn);
    if (trace) L.label("gemm_bf16 " + std::to_string(n) + "x" + std::to_string(k));
    L.launch(lib.get(device, gl.module, gl.kernel),
             {w, n, k, k, x, k, count, scratch, n, 0u, 0u, 1.f, nullptr, gl.band, 0u, 0u},
             gl.groups_n(n), gl.groups_t(rows), 1, gl.local_x);
  };
  product(D.fc, E, shape.feat_dim(), features, 2);
  L.launch(lib.get(device, module, "df_norm"), {scratch, D.hnorm, count, nullptr, normalized, E, shape.rms_norm_eps},
           rows, 1, 1, 256);
  for (auto &ly : D.layers) {
    product(ly.qkv + size_t(qd) * E, 2 * kd, E, normalized, 1);
    L.launch(lib.get(device, module, "df_prep"),
             {nullptr, scratch, scratch + kd, 2 * kd, nullptr, nullptr, ly.kn, 0u, D.nkv,
              ly.rk, ly.rv, nullptr, packed, shape.ring_len(), shape.rope_base, shape.rms_norm_eps},
             D.nkv, rows, 1, shape.head_dim);
  }
}

}  // namespace engine::shared
