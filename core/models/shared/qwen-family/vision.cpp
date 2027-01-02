// Images in a slot's prompt (docs/spec/MODEL_VISION.md; ADR-0031): the positions they give every later cell (section
// 4.2), what the decode step reads of them, and the encoder from an image's pixels to its rows of the text model's
// input (sections 2 and 3). The encoder runs just before the prompt chunk that holds part of an image's block, its
// weights streamed a stage at a time into two slots, its activations in the prompt path's regions A and B. With two
// cards each takes half the merge windows and sends its rows of each layer's K and V to the other card.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "ggml.h"
#include "models/shared/kernel_layout.h"
#include "models/shared/qwen-family/mrope.h"
#include "models/shared/qwen-family/vision.h"
#include "models/shared/qwen-family/vision_buffers.h"

namespace engine::qwen_family {

using namespace detail;
using model_ops::align256;

namespace {

constexpr uint32_t kTokensMax = 4096;  // section 4.3

VisionShape projector_shape(const GgufModel &g, uint32_t width) {
  if (g.get_string("general.architecture") != "clip" || g.get_string("clip.projector_type") != "qwen3vl_merger")
    throw std::runtime_error("not a qwen3vl_merger encoder");
  const auto &pos = g.tensor("v.position_embd.weight").shape;
  if (pos.size() != 2 || !pos[1] || pos[1] > UINT32_MAX)
    throw std::runtime_error("invalid vision position table");
  const uint32_t grid = (uint32_t)std::sqrt((double)pos[1]);
  auto dim = [&](const std::string &field) {
    const int64_t n = g.get_int("clip.vision." + field);
    if (n <= 0 || n > UINT32_MAX) throw std::runtime_error("invalid clip.vision." + field);
    return (uint32_t)n;
  };
  VisionShape s{dim("block_count"), dim("embedding_length"), dim("feed_forward_length"), dim("attention.head_count"),
                dim("patch_size"), dim("spatial_merge_size"), dim("projection_dim"), grid,
                (float)g.get_float("clip.vision.attention.layer_norm_epsilon")};
  s.validate();
  if (s.out != width)
    throw std::runtime_error("clip.vision.projection_dim must match the text model's embedding_length (" +
                             std::to_string(width) + ")");
  if (pos[0] != s.d || pos[1] != grid * grid) throw std::runtime_error("expected a square vision position table");
  return s;
}

// The file's id of the token whose text is `text`, from tokenizer.ggml.tokens; kNoToken when it has none.
int32_t token_id(const std::map<std::string, GgufValue> &meta, const std::string &text) {
  auto it = meta.find("tokenizer.ggml.tokens");
  if (it == meta.end()) throw std::runtime_error("GGUF key missing: tokenizer.ggml.tokens");
  const auto *tokens = std::get_if<std::vector<std::string>>(&it->second);
  if (!tokens) throw std::runtime_error("GGUF key is not a string array: tokenizer.ggml.tokens");
  auto at = std::find(tokens->begin(), tokens->end(), text);
  return at == tokens->end() ? kNoToken : (int32_t)(at - tokens->begin());
}

// The four products of a layer in its stage: qkv, out, up, down (rows padded to 32).
struct LayerOffsets {
  uint64_t qkv, out, up, down, bytes;
};
LayerOffsets layer_offsets(const VisionShape &s) {
  LayerOffsets o{};
  o.qkv = 0;
  o.out = align256(o.qkv + (uint64_t)3 * s.d * s.d * 2);
  o.up = align256(o.out + (uint64_t)s.d * s.d * 2);
  o.down = align256(o.up + (uint64_t)s.ff * s.d * 2);
  o.bytes = align256(o.down + (uint64_t)s.d * s.ff_stride() * 2);
  return o;
}

// The event of kind k (0 staged, 1 free: per stage; 2 kv sent, 3 attention done: per layer) for card c.
uint32_t vev(uint32_t k, uint32_t i, uint32_t c, uint32_t C, uint32_t layers) {
  const uint32_t stages = layers + 2;
  const uint32_t base[] = {0, stages, 2 * stages, 2 * stages + layers};
  return (base[k] + i) * C + c;
}

// ggml's GELU table on the CPU (section 3.4), as ggml-cpu.c fills it: by the bits of an fp16 x, the fp16 value of the
// tanh form computed in f32 with tanhf.
std::vector<uint16_t> gelu_table() {
  std::vector<uint16_t> t(1 << 16);
  for (uint32_t i = 0; i < t.size(); i++) {
    const float x = ggml_fp16_to_fp32((ggml_fp16_t)i);
    t[i] = ggml_fp32_to_fp16(0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x))));
  }
  return t;
}

std::string vblk(uint32_t l, const char *name) { return "v.blk." + std::to_string(l) + "." + name; }

}  // namespace

ImageShape image_shape_of(const std::map<std::string, GgufValue> &meta) {
  return {token_id(meta, "<|image_pad|>"), token_id(meta, "<|video_pad|>")};
}

void Vision::load(const Options &opt, uint32_t chunk, uint32_t width, ImageShape &image, bool p2p,
                  const std::string &module, ze::Runtime &rt,
                  std::span<const VisionBinding> bindings, const Resident *old) {
  check_vision_input(chunk, width);
  if (bindings.empty() || bindings.size() > 2) throw std::runtime_error("vision needs one or two cards");
  const bool first = !vgguf_;
  p2p_ = p2p;
  module_ = module;
  attention_ = module + "_attn";
  cards_.clear();
  for (const auto &b : bindings) cards_.push_back(&b.card);
  if (first) vgguf_ = old ? old->source.vgguf_ : std::make_shared<GgufModel>(opt.vision_path);
  const GgufModel &g = *vgguf_;
  shape_ = projector_shape(g, width);
  const VisionShape &s = shape_;
  image.patch_bytes = s.patch_bytes();
  image.merge = s.merge;
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    auto it = g.metadata().find(key);
    const auto *v = it == g.metadata().end() ? nullptr : std::get_if<std::vector<double>>(&it->second);
    const float want = std::string(key).ends_with("mean") ? V_PIX_MEAN : V_PIX_STD;
    if (!v || v->size() != 3 || std::any_of(v->begin(), v->end(), [&](double x) { return (float)x != want; }))
      throw std::runtime_error(std::string("an encoder with another ") + key);
  }
  const std::vector<uint64_t> patch{s.side, s.side, 3, s.d};
  const float *w0 = reinterpret_cast<const float *>(tensor("v.patch_embd.weight", QT_F32, patch).data);
  const float *w1 = reinterpret_cast<const float *>(tensor("v.patch_embd.weight.1", QT_F32, patch).data);
  const uint32_t C = bindings.size();
  if (first) {
    // The largest image the regions hold, on every card.
    std::vector<const uint64_t *> region_bytes;
    for (const auto &b : bindings) region_bytes.push_back(b.sizes);
    const uint32_t W = old ? old->source.limit()
                           : image_windows(s, std::min(kTokensMax, chunk - 2), C, region_bytes.data());
    if (!W) throw std::runtime_error("the prompt regions hold no image");
    vmax_tokens_ = W;
    vpix_ = static_cast<uint8_t *>(rt.alloc_host((size_t)s.patches() * W * s.patch_bytes() * kFramesMax));
    venc_ = static_cast<float *>(rt.alloc_host((size_t)W * s.out * 4));
    if (old && old->source.venc_slot_ >= 0) {
      venc_slot_ = old->source.venc_slot_;
      venc_index_ = old->source.venc_index_;
      std::memcpy(venc_, old->source.venc_, size_t(W) * s.out * 4);
    }
    vcount_ = static_cast<uint32_t *>(rt.alloc_host(64 * C));
    if (C > 1 && !p2p_) {
      const size_t kv_bytes = (size_t)s.patches() * W * s.qkv_stride() * 2;
      vk_host_ = static_cast<uint16_t *>(rt.alloc_host(kv_bytes));
      vv_host_ = static_cast<uint16_t *>(rt.alloc_host(kv_bytes));
    }
    vevents_ = std::make_unique<ze::EventPool>(rt, 4 * (s.layers + 1) * C);
  }

  // Transpose to [patch bytes][embedding]: sum the filters for a still, keep them in frame order for video.
  std::vector<float> wt((size_t)s.patch_bytes() * s.d), wt2((size_t)kFramesMax * s.patch_bytes() * s.d);
  if (!old) {
    const size_t f1 = (size_t)s.patch_bytes() * s.d;
    for (uint32_t o = 0; o < s.d; o++)
      for (uint32_t k = 0; k < s.patch_bytes(); k++) {
        const float a = w0[(size_t)o * s.patch_bytes() + k], b = w1[(size_t)o * s.patch_bytes() + k];
        wt[(size_t)k * s.d + o] = a + b;
        wt2[(size_t)k * s.d + o] = a;
        wt2[f1 + (size_t)k * s.d + o] = b;
      }
  }

  const std::vector<uint16_t> gelu = gelu_table();

  for (const auto &b : bindings) {
    VisionCard &V = b.card;
    V.dev = b.dev;
    if (old) {
      const auto &a = *old->source.cards_.front();
      auto clone = [&]<typename T>(T *p) {
        const size_t bytes = old->rt.allocation_size(p);
        auto *dst = static_cast<T *>(rt.alloc_device(b.dev, bytes));
        old->transfer.copy({&b.upload, dst}, {a.list.get(), p}, bytes);
        return dst;
      };
      V.wt = clone(a.wt);
      V.wt2 = clone(a.wt2);
      V.gelu = clone(a.gelu);
      V.pbias = clone(a.pbias);
      V.pos = clone(a.pos);
      for (const auto &l : a.layers)
        V.layers.push_back({clone(l.ln1w), clone(l.ln1b), clone(l.bqkv), clone(l.bout), clone(l.ln2w),
                            clone(l.ln2b), clone(l.bup), clone(l.bdown)});
      V.post_w = clone(a.post_w);
      V.post_b = clone(a.post_b);
      V.b0 = clone(a.b0);
      V.b2 = clone(a.b2);
    } else {
      auto upload = [&](const void *p, size_t bytes) {
        void *dst = rt.alloc_device(b.dev, bytes);
        b.upload.copy(dst, p, bytes);
        b.upload.synchronize();
        return dst;
      };
      auto f32 = [&](const std::string &name, uint64_t n) {
        return static_cast<float *>(upload(tensor(name, QT_F32, {n}).data, n * 4));
      };
      V.wt = static_cast<float *>(upload(wt.data(), wt.size() * 4));
      V.wt2 = static_cast<float *>(upload(wt2.data(), wt2.size() * 4));
      V.gelu = static_cast<uint16_t *>(upload(gelu.data(), gelu.size() * 2));
      V.pbias = f32("v.patch_embd.bias", s.d);
      const auto &pos = tensor("v.position_embd.weight", QT_F32, {s.d, s.grid * s.grid});
      V.pos = static_cast<float *>(upload(pos.data, pos.bytes));
      for (uint32_t l = 0; l < s.layers; l++)
        V.layers.push_back({f32(vblk(l, "ln1.weight"), s.d), f32(vblk(l, "ln1.bias"), s.d),
                            f32(vblk(l, "attn_qkv.bias"), 3 * s.d), f32(vblk(l, "attn_out.bias"), s.d),
                            f32(vblk(l, "ln2.weight"), s.d), f32(vblk(l, "ln2.bias"), s.d),
                            f32(vblk(l, "ffn_up.bias"), s.ff), f32(vblk(l, "ffn_down.bias"), s.d)});
      V.post_w = f32("v.post_ln.weight", s.d);
      V.post_b = f32("v.post_ln.bias", s.d);
      V.b0 = f32("mm.0.bias", s.merged());
      V.b2 = f32("mm.2.bias", s.out);
    }
    bind_regions(b);
    V.list = std::make_unique<ze::List>(rt, b.dev, ze::List::immediate);
    V.copy = std::make_unique<ze::List>(rt, b.dev, ze::List::immediate, true);
  }
  if (!first)
    for (const auto &[name, t] : g.tensors()) g.release(t);
}

const GgufTensor &Vision::tensor(const std::string &name, uint32_t type, const std::vector<uint64_t> &shape) const {
  const GgufTensor &t = vgguf_->tensor(name);
  if (t.type != type || t.shape != shape) throw std::runtime_error("unexpected tensor " + name);
  return t;
}

void Vision::pack(ze::Runtime &rt, HostPool &host, [[maybe_unused]] const Options &opt,
                  [[maybe_unused]] uint64_t slot_bytes, const Vision *old) {
  const VisionShape &s = shape_;
  // Pack once. The slab and driver allocations survive sleep.
  const LayerOffsets lo = layer_offsets(s);
  struct Matrices {
    const GgufTensor &qkv, &out, &up, &down;
  };
  std::vector<Matrices> matrices;
  for (uint32_t l = 0; l < s.layers; l++) {
    auto matrix = [&](const char *name, uint32_t k, uint32_t n) -> const GgufTensor & {
      return tensor(vblk(l, name), QT_BF16, {k, n});
    };
    matrices.push_back({matrix("attn_qkv.weight", s.d, 3 * s.d), matrix("attn_out.weight", s.d, s.d),
                        matrix("ffn_up.weight", s.d, s.ff), matrix("ffn_down.weight", s.ff, s.d)});
  }
  const auto &mm0 = tensor("mm.0.weight", QT_BF16, {s.merged(), s.merged()});
  const auto &mm2 = tensor("mm.2.weight", QT_BF16, {s.merged(), s.out});
  std::vector<uint64_t> sizes(s.layers, lo.bytes);
  sizes.push_back(align256(mm0.bytes));
  sizes.push_back(align256(mm2.bytes));

  uint64_t budget = 0;
#ifdef ENGINE_STREAM_VISION_WEIGHTS
  budget = shared::vision_budget(host, opt, slot_bytes, 1ull << 30);
#endif
  weights_.allocate(rt, host, budget, sizes);
  if (old) {
    if (weights_.size() != old->weights_.size()) throw std::logic_error("changed image projector shape");
    std::memcpy(weights_.at(0), old->weights_.at(0), weights_.size());
    return;
  }
  std::memset(weights_.at(0), 0, weights_.size());
  for (uint32_t l = 0; l < s.layers; l++) {
    uint8_t *st = weights_.at(l);
    const auto &m = matrices[l];
    std::memcpy(st + lo.qkv, m.qkv.data, m.qkv.bytes);
    std::memcpy(st + lo.out, m.out.data, m.out.bytes);
    std::memcpy(st + lo.up, m.up.data, m.up.bytes);
    for (uint32_t r = 0; r < s.d; r++)
      std::memcpy(st + lo.down + (uint64_t)r * s.ff_stride() * 2, m.down.data + (uint64_t)r * s.ff * 2, s.ff * 2);
  }
  std::memcpy(weights_.at(s.layers), mm0.data, mm0.bytes);
  std::memcpy(weights_.at(s.layers + 1), mm2.data, mm2.bytes);
  for (const auto &[name, t] : vgguf_->tensors()) vgguf_->release(t);
}

void Vision::bind_regions(const VisionBinding &b) const {
  auto &V = b.card;
  std::array<void **, 9> at = {(void **)&V.y, (void **)&V.h, (void **)&V.k, (void **)&V.v,  (void **)&V.x,
                               (void **)&V.q, (void **)&V.a, (void **)&V.o, (void **)&V.pix};
  if (!carve(act_bytes(shape_, vmax_tokens_, uint32_t(cards_.size())), b.regions, b.sizes, &at))
    throw std::runtime_error("the prompt regions no longer hold the largest image");
}

uint64_t Vision::stage_slot() const {
  // Size the same three kinds of stage as pack(), before the expert cache is chosen.
  const uint64_t merged = shape_.merged();
  return std::max(layer_offsets(shape_).bytes, align256(2 * merged * std::max<uint64_t>(merged, shape_.out)));
}

void Vision::bind_slots(VisionCard &card, uint8_t *stage, uint64_t slot_bytes) const {
  if (!stage || slot_bytes < weights_.largest()) throw std::logic_error("undersized vision staging");
  card.slot[0] = stage;
  card.slot[1] = stage + slot_bytes;
}

void Vision::encode(const Image &im, float *out, ze::Library &lib, Pool &pool) {
  if (!vmax_tokens_ || cards_.empty() || !weights_.size())
    throw std::runtime_error("no image encoder (Options::vision_path)");
  const VisionShape &s = shape_;
  const ImageBlock b{im.first, im.grid_h, im.grid_w, s.merge};
  const uint32_t W = b.tokens(), N = s.patches() * W;
  const uint32_t F = im.frames;
  if (!im.pixels || (F != 1 && F != kFramesMax) || !W || im.grid_h % s.merge || im.grid_w % s.merge ||
      (uint64_t)(im.grid_h / s.merge) * (im.grid_w / s.merge) > vmax_tokens_)
    throw std::runtime_error("an image the encoder cannot take");
  if (ze::queue_stuck()) throw std::runtime_error("cannot encode an image on a stuck queue");
  // Two cards when each has windows to take.
  const uint32_t C = W >= 2 ? uint32_t(cards_.size()) : 1, Call = uint32_t(cards_.size());
  std::memcpy(vpix_, im.pixels, (size_t)N * s.patch_bytes() * F);
  for (uint32_t i = 0; i < vevents_->size(); i++) ZE_CHECK(zeEventHostReset((*vevents_)[i]));
  const LayerOffsets lo = layer_offsets(s);
  const float one = 1.0f, scale = 1.0f / std::sqrt((float)s.head());
  const uint32_t zero = 0, gh = im.grid_h, gw = im.grid_w;
  // The cards' commands are appended layer by layer, the cards in turn, so that every event a list waits for is
  // signalled by a command appended before the wait: an immediate list's append can block until the card has run
  // what came before, which would never happen if the card waited for a command still to be appended.
  auto ev = [&](uint32_t k, uint32_t i, uint32_t cc) { return (*vevents_)[vev(k, i, cc, Call, s.layers)]; };
  auto vk = [&](uint32_t c, const char *name) { return lib.get(cards_[c]->dev, module_, name); };
  auto gemm = [&](uint32_t c, const uint8_t *w, uint32_t n, uint32_t k, uint32_t ldw, const uint16_t *x, uint32_t ldx,
                  const uint32_t *ntok, uint32_t rows, float *y) {
    const auto gl = kernel_layout::select_gemm(lib.arch(cards_[c]->dev), true, n, k);
    cards_[c]->list->launch(lib.get(cards_[c]->dev, gl.module, gl.kernel),
                                {w, n, k, ldw, x, ldx, ntok, y, n, zero, zero, one, (uint16_t *)nullptr, gl.band, zero, zero},
                                gl.groups_n(n), gl.groups_t(rows), 1, gl.local_x);
  };
  // Card c takes windows [w0[c], w0[c + 1]): R[c] rows from row r0[c].
  std::vector<uint32_t> w0(C + 1), R(C), r0(C);
  for (uint32_t c = 0; c <= C; c++) w0[c] = W * c / C;
  for (uint32_t c = 0; c < C; c++) {
    R[c] = s.patches() * (w0[c + 1] - w0[c]);
    r0[c] = s.patches() * w0[c];
    vcount_[16 * c] = R[c];
    vcount_[16 * c + 1] = R[c] / s.patches();
  }
  // A stage's weights into its slot, once the stage two before has finished with it.
  auto stage = [&](uint32_t c, uint32_t index) {
    VisionCard &V = *cards_[c];

    const auto *src = weights_.source(
        index, c, C,
        [&](uint32_t prev, uint32_t peer) {
          const auto r = zeEventHostSynchronize(ev(0, prev, peer), 60'000'000'000ull);
          if (r != ZE_RESULT_SUCCESS) ze::mark_stuck();
          ZE_CHECK(r);
        },
        [&](uint8_t *slot, const uint8_t *data, uint64_t bytes) {
          constexpr uint64_t chunk = 1 << 20;
          pool.run((bytes + chunk - 1) / chunk, [&](uint64_t i) {
            const uint64_t at = i * chunk;
            std::memcpy(slot + at, data + at, std::min<uint64_t>(chunk, bytes - at));
          });
        });
    if (index >= 2) V.copy->wait({ev(1, index - 2, c)});
    V.copy->copy(V.slot[index % 2], src, weights_.bytes(index), ev(0, index, c));
  };
  auto drain = [&] {
    for (uint32_t c = 0; c < C; c++) {
      cards_[c]->list->synchronize();
      cards_[c]->copy->synchronize();
    }
  };
  // All producers precede their waits, so even a partial set of appends can drain.
  struct Pending {
    decltype(drain) &finish;
    bool done = false;
    ~Pending() {
      if (done || ze::queue_stuck()) return;
      try {
        finish();
      } catch (...) {
        ze::mark_stuck();
      }
    }
  } pending{drain};
  for (uint32_t c = 0; c < C; c++) {
    VisionCard &V = *cards_[c];
    stage(c, 0);
    stage(c, 1);
    V.list->copy(V.pix, vpix_ + (size_t)r0[c] * s.patch_bytes() * F, (size_t)R[c] * s.patch_bytes() * F);
    V.list->launch(vk(c, "v_embed"), {V.pix, R[c], r0[c], gh, gw, F, F == 1 ? V.wt : V.wt2, V.pbias, V.pos,
                                      V.x, s.d, s.patch_bytes(), s.grid, s.merge},
                   (R[c] + V_EMB_PATCHES - 1) / V_EMB_PATCHES, (s.d - 1) / (V_EMB_COLS * V_EMB_WI) + 1, 1, V_EMB_WI);
  }
  for (uint32_t l = 0; l < s.layers; l++) {
    // To each card's K and V for the layer, and on to the other card's.
    for (uint32_t c = 0; c < C; c++) {
      VisionCard &V = *cards_[c];
      ze::List &L = *V.list;
      const VisionCard::Layer &Ly = V.layers[l];
      const uint8_t *st = V.slot[l % 2];
      const size_t kv0 = (size_t)r0[c] * s.qkv_stride();
      L.wait({ev(0, l, c)});
      L.launch(vk(c, "v_norm"), {V.x, R[c], Ly.ln1w, Ly.ln1b, V.a, s.d, s.eps}, R[c], 1, 1, 16);
      gemm(c, st + lo.qkv, 3 * s.d, s.d, s.d, V.a, s.d, &vcount_[16 * c], R[c], V.y);
      L.launch(vk(c, "v_qkv"), {V.y, Ly.bqkv, R[c], r0[c], gw, V.q, V.k + kv0, V.v + kv0,
                                s.d, s.head(), s.merge}, (s.d + 127) / 128, R[c], 1, 64);
      if (C > 1) {
        // Into the other card's K and V, or pinned host staging without peer access (ADR-0080), once the other card
        // has finished with the last layer's.
        if (l > 0) L.wait({ev(3, l - 1, 1 - c)});
        if (p2p_) {
          VisionCard &peer = *cards_[1 - c];
          L.copy(peer.k + kv0, V.k + kv0, (size_t)R[c] * s.qkv_stride() * 2);
          L.copy(peer.v + kv0, V.v + kv0, (size_t)R[c] * s.qkv_stride() * 2, ev(2, l, c));
        } else {
          L.copy(vk_host_ + kv0, V.k + kv0, (size_t)R[c] * s.qkv_stride() * 2);
          L.copy(vv_host_ + kv0, V.v + kv0, (size_t)R[c] * s.qkv_stride() * 2, ev(2, l, c));
        }
      }
    }
    // The rest of the layer, and the stage two ahead into the slot it frees.
    for (uint32_t c = 0; c < C; c++) {
      VisionCard &V = *cards_[c];
      ze::List &L = *V.list;
      const VisionCard::Layer &Ly = V.layers[l];
      const uint8_t *st = V.slot[l % 2];
      const uint32_t *nrows = &vcount_[16 * c];
      if (C > 1) {
        L.wait({ev(2, l, 1 - c)});
        if (!p2p_) {
          const size_t pkv0 = (size_t)r0[1 - c] * s.qkv_stride();
          const size_t pbytes = (size_t)R[1 - c] * s.qkv_stride() * 2;
          L.copy(V.k + pkv0, vk_host_ + pkv0, pbytes);
          L.copy(V.v + pkv0, vv_host_ + pkv0, pbytes);
        }
      }
      const auto va = kernel_layout::select_vision_attn(lib.arch(cards_[c]->dev));
      L.launch(lib.get(cards_[c]->dev, attention_, "v_attn"), {V.q, R[c], V.k, V.v, N, scale, V.o, s.head()},
               s.heads, (R[c] + va.rows_per_wg - 1) / va.rows_per_wg, (s.head() - 1) / (16 * V_ATTN_TILES) + 1,
               va.local_x);
      if (C > 1) L.signal(ev(3, l, c));
      gemm(c, st + lo.out, s.d, s.d, s.d, V.o, s.d, nrows, R[c], V.y);
      L.launch(vk(c, "v_residual"), {V.x, V.y, Ly.bout, R[c], s.d}, (s.d + 63) / 64, R[c], 1, 64);
      L.launch(vk(c, "v_norm"), {V.x, R[c], Ly.ln2w, Ly.ln2b, V.a, s.d, s.eps}, R[c], 1, 1, 16);
      gemm(c, st + lo.up, s.ff, s.d, s.d, V.a, s.d, nrows, R[c], V.y);
      L.launch(vk(c, "v_bias_gelu"), {V.y, s.ff, Ly.bup, s.ff, R[c], V.h, s.ff_stride(), V.gelu},
               (s.ff_stride() + 63) / 64, R[c], 1, 64);
      gemm(c, st + lo.down, s.d, s.ff, s.ff_stride(), V.h, s.ff_stride(), nrows, R[c], V.y);
      L.launch(vk(c, "v_residual"), {V.x, V.y, Ly.bdown, R[c], s.d}, (s.d + 63) / 64, R[c], 1, 64);
      L.signal(ev(1, l, c));
      stage(c, l + 2);
    }
  }
  // The merger: each window's normed patches are one row (section 3.3).
  for (uint32_t c = 0; c < C; c++) {
    VisionCard &V = *cards_[c];
    ze::List &L = *V.list;
    const uint32_t T = R[c] / s.patches(), *nwin = &vcount_[16 * c + 1];
    L.launch(vk(c, "v_norm"), {V.x, R[c], V.post_w, V.post_b, V.a, s.d, s.eps}, R[c], 1, 1, 16);
    L.wait({ev(0, s.layers, c)});
    gemm(c, V.slot[s.layers % 2], s.merged(), s.merged(), s.merged(), V.a, s.merged(), nwin, T, V.y);
    L.signal(ev(1, s.layers, c));
    L.launch(vk(c, "v_bias_gelu"), {V.y, s.merged(), V.b0, s.merged(), T, V.h, s.merged(), V.gelu},
             (s.merged() + 63) / 64, T, 1, 64);
    L.wait({ev(0, s.layers + 1, c)});
    gemm(c, V.slot[(s.layers + 1) % 2], s.out, s.merged(), s.merged(), V.h, s.merged(), nwin, T, V.y);
    L.signal(ev(1, s.layers + 1, c));
    L.launch(vk(c, "v_bias"), {V.y, V.b2, s.out, T, V.y}, (s.out + 63) / 64, T, 1, 64);
    L.copy(out + (size_t)w0[c] * s.out, V.y, (size_t)T * s.out * 4);
  }
  drain();
  pending.done = true;
}

void Vision::set_images(uint32_t slot, std::span<const Image> images, uint32_t context,
                        std::vector<Image> &out, std::vector<ImageBlock> &positions) {
  const uint32_t merge = vmax_tokens_ ? shape_.merge : 2;  // position-only requests without a projector
  std::vector<Image> ims;
  std::vector<ImageBlock> blocks;
  for (uint32_t i = 0; i < images.size(); i++) {
    const Image &im = images[i];
    if (im.frames != 1 && im.frames != 2) throw std::runtime_error("an image has one frame or two");
    if (im.grid_h == 0 || im.grid_w == 0 || im.grid_h % merge || im.grid_w % merge)
      throw std::runtime_error("an image needs a nonempty grid of whole merge windows");
    ImageBlock b{im.first, im.grid_h, im.grid_w, merge};
    if (i > 0 && im.first < blocks.back().first + blocks.back().tokens())
      throw std::runtime_error("images in order, their blocks apart");
    if (im.first + (uint64_t)(im.grid_h / merge) * (im.grid_w / merge) > context)
      throw std::runtime_error("an image past the context");
    if (im.pixels && b.tokens() > vmax_tokens_) throw std::runtime_error("an image larger than image_tokens_max()");
    ims.push_back(im);
    blocks.push_back(b);
  }
  out = std::move(ims);
  positions = std::move(blocks);
  if (venc_slot_ == static_cast<int64_t>(slot)) invalidate();
}

void Vision::place(uint32_t slot, uint32_t pos0, uint32_t n, float *dest, const std::vector<Image> &images,
                   const std::vector<ImageBlock> &blocks, ze::Library &lib, Pool &pool) {
  for (size_t i = 0; i < images.size(); i++) {
    const Image &im = images[i];
    const ImageBlock &b = blocks[i];
    const uint32_t lo = std::max(pos0, b.first), hi = std::min(pos0 + n, b.first + b.tokens());
    if (lo >= hi) continue;
    if (!im.pixels) throw std::runtime_error("an image's block without its pixels");
    if (venc_slot_ != (int64_t)slot || venc_index_ != i) {
      venc_slot_ = -1;
      encode(im, venc_, lib, pool);
      venc_slot_ = slot;
      venc_index_ = i;
    }
    std::memcpy(dest + (size_t)(lo - pos0) * shape_.out, venc_ + (size_t)(lo - b.first) * shape_.out,
                (size_t)(hi - lo) * shape_.out * 4);
  }
}

}  // namespace engine::qwen_family
