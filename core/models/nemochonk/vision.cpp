#include "models/nemochonk/vision.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

#include "load/safetensors.h"
#include "models/nemochonk/gguf.h"
#include "models/nemochonk/rows.h"
#include "models/shared/vision_weights.h"
#include "quant.h"
#include "ze/ze.h"

namespace engine::nemochonk {
namespace {

void check(const Json &params) {
  const auto &v = params.at("vision_encoder");
  const auto expected = parse_json(R"({
    "image_token_id":10, "image_break_token_id":12, "image_end_token_id":13,
    "intermediate_size":6144, "num_hidden_layers":30, "num_attention_heads":16,
    "mm_projector_id":"patch_merge", "spatial_merge_size":2, "hidden_size":2048,
    "num_channels":3, "max_image_size":1540, "patch_size":14, "rope_theta":10000,
    "add_pre_mm_projector_layer_norm":true, "adapter_bias":false, "projector_gelu_tanh_approximate":true
  })");
  for (const auto &[key, want] : expected.object) {
    const auto &got = v.at(key);
    if (got.kind != want.kind || got.number != want.number || got.boolean != want.boolean || got.string != want.string)
      throw std::invalid_argument("unsupported Nano vision_encoder." + key);
  }
}

void check(const GgufModel &f) {
  if (f.get_string("general.architecture") != "clip" || f.get_string("general.type") != "mmproj" ||
      f.get_string("clip.projector_type") != "pixtral" || !f.get_int("clip.has_vision_encoder") ||
      f.get_int("clip.vision.block_count") != 30 || f.get_int("clip.vision.attention.head_count") != 16 ||
      f.get_int("clip.vision.embedding_length") != 2048 || f.get_int("clip.vision.feed_forward_length") != 6144 ||
      f.get_int("clip.vision.projection_dim") != 3072 || f.get_int("clip.vision.spatial_merge_size") != 2 ||
      f.get_int("clip.vision.image_size") != 1540 || f.get_int("clip.vision.patch_size") != Pixtral::patch ||
      f.get_float("clip.rope.freq_base") != 10000 || !f.get_int("clip.use_silu") ||
      float(f.get_float("clip.vision.attention.layer_norm_epsilon")) != 1e-5f)
    throw std::invalid_argument("expected a Nano Pixtral GGUF projector");
  auto rgb = [&](const char *key, const float *expected) {
    const auto it = f.metadata().find(key);
    const auto *v = it == f.metadata().end() ? nullptr : std::get_if<std::vector<double>>(&it->second);
    if (!v || v->size() != 3 || !std::equal(v->begin(), v->end(), expected))
      throw std::invalid_argument(std::string("unsupported Nano projector: ") + key);
  };
  rgb("clip.vision.image_mean", Pixtral::means);
  rgb("clip.vision.image_std", Pixtral::stds);
}

}  // namespace

VisionPlan::VisionPlan(const std::string &path, Pixtral &t, bool resident) {
  Safetensors files;
  std::optional<GgufModel> projector;
  if (!resident && safetensors_path(path)) {
    const SafetensorsSource source(path);
    check(source.params);
    files = source.read();
    paths = files.paths;
  } else if (!resident) {
    projector.emplace(path);
    check(*projector);
    paths = projector->files();
  }

  auto bind = [&](Pixtral::Weight &dst, const std::string &name, const std::string &gguf,
                  const std::vector<uint64_t> &dims) {
    Weight w{QT_BF16, dims};
    if (projector) {
      const auto &v = projector->tensor(gguf + ".weight");
      const bool dense = v.type == QT_BF16 || v.type == QT_F16 || v.type == QT_F32;
      if (!std::equal(dims.rbegin(), dims.rend(), v.shape.begin(), v.shape.end()) ||
          (!dense && (v.type != QT_Q8_0 || dims.back() % 32)))
        throw std::invalid_argument("unsupported Nano projector type or shape: " + v.name);
      w.storage = v.type;
      w.data = {v.shard, v.offset, v.bytes};
    } else if (!resident) {
      const auto it = files.tensors.find(name + ".weight");
      if (it == files.tensors.end() || it->second.dtype != "BF16" || it->second.shape != dims)
        throw std::invalid_argument("expected Nano vision BF16 tensor with published shape: " + name);
      w.storage = QT_BF16;
      w.data = it->second.span;
    }
    bytes += w.plane_bytes();
    stages.back() += w.plane_bytes();
    tensors.emplace_back(&dst, std::move(w));
  };
  const auto d = t.width, h = t.hidden, e = t.output;
  stages.push_back(0);
  bind(t.conv, "vision_encoder.patch_conv", "v.patch_embd", {d, 3, t.patch, t.patch});
  bind(t.pre, "vision_encoder.ln_pre", "v.pre_ln", {d});
  t.layers.resize(30);
  for (size_t i = 0; i < t.layers.size(); ++i) {
    stages.push_back(0);
    auto &l = t.layers[i];
    const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
    const auto g = "v.blk." + std::to_string(i) + ".";
    bind(l.attn_norm, p + "attention_norm", g + "ln1", {d});
    bind(l.q, p + "attention.wq", g + "attn_q", {d, d});
    bind(l.k, p + "attention.wk", g + "attn_k", {d, d});
    bind(l.v, p + "attention.wv", g + "attn_v", {d, d});
    bind(l.out, p + "attention.wo", g + "attn_out", {d, d});
    bind(l.ffn_norm, p + "ffn_norm", g + "ln2", {d});
    bind(l.gate, p + "feed_forward.w1", g + "ffn_gate", {h, d});
    bind(l.up, p + "feed_forward.w3", g + "ffn_up", {h, d});
    bind(l.down, p + "feed_forward.w2", g + "ffn_down", {d, h});
  }
  stages.push_back(0);
  bind(t.post, "pre_mm_projector_norm", "mm.input_norm", {d});
  bind(t.merger, "patch_merger.merging_layer", "mm.patch_merger", {d, d * 4});
  bind(t.in, "vision_language_adapter.w_in", "mm.1", {e, d});
  bind(t.out, "vision_language_adapter.w_out", "mm.2", {e, e});
}

Vision::Vision(ze::Runtime &rt, ze::Library &lib, HostPool &pool, const Options &opt,
               [[maybe_unused]] uint64_t slot_bytes, const Vision *old)
    : workers_(opt.cpu_threads ? opt.cpu_threads - 1 : 0), images_(opt.slots) {
  const VisionPlan plan(opt.vision_path, tower_, old != nullptr);
  uint64_t largest = 0;
  if (!old) for (const auto &entry : plan.tensors) {
    const auto &s = entry.second.data;
    largest = std::max(largest, DirectReader::span(s.offset, s.bytes));
  }
  uint64_t budget = 0;
#ifdef ENGINE_STREAM_VISION_WEIGHTS
  budget = shared::vision_budget(pool, opt, slot_bytes, 4ull << 30);
#endif
  const auto total = opt.card_memory(rt.cards()[0].memory);
  uint8_t *dst = nullptr;
  try {
    weights_.allocate(rt, pool, budget, plan.stages);
    dst = weights_.at(0);
    device_.emplace(rt, lib, total - std::min(total, opt.reserve_bytes));
  } catch (const std::runtime_error &e) {
    std::fprintf(stderr, "engine: Pixtral host staging unavailable: %s; using CPU\n", e.what());
  }
  if (!dst) dst = shared::vision_slab(pool, budget, plan.bytes);
  if (!dst) {
    rt.charge_host(plan.bytes);
    fallback_ = aligned_buffer(plan.bytes);
    dst = fallback_.get();
  }
  std::optional<DirectReader> reader;
  if (old) {
    images_ = old->images_;
    std::memcpy(dst, old->tower_.conv, plan.bytes);
  } else {
    reader.emplace(plan.paths);
  }
  auto bounce = old ? AlignedBuffer{} : aligned_buffer(largest);
  for (const auto &[address, weight] : plan.tensors) {
    const auto &s = weight.data;
    if (!old) {
      const auto *src = reader->read(s.shard, s.offset, s.bytes, bounce.get());
      restore_trunk(weight, {src, s.bytes}, {dst, weight.plane_bytes()});
    }
    *address = reinterpret_cast<const ggml_bf16_t *>(dst);
    dst += weight.plane_bytes();
  }
  const size_t capacity = std::max(kRows, std::min(opt.prompt_chunk, opt.max_ctx));
  const size_t words = capacity * 3 * tower_.output;
  stage_ = {static_cast<uint16_t *>(rt.alloc_host(words * sizeof(uint16_t))), words};
}

void Vision::set(uint32_t slot, std::span<const Image> images) {
  auto &current = images_.at(slot);
  current.clear();
  for (const auto &im : images) {
    const auto n = image_block_tokens(shape, im.frames, im.grid_h, im.grid_w);
    if (!im.pixels || !n || n > limit) throw std::invalid_argument("invalid Nano image");
    current.push_back({im, {}});
  }
}

void Vision::place(uint32_t slot, uint32_t pos, uint32_t n, uint32_t streams, bool last_consumer, const Copy &copy) {
  const size_t width = tower_.output, stride = width * streams;
  if (!stride || n > stage_.size() / stride) throw std::invalid_argument("invalid Nano projection span");
  for (auto &[im, rows] : images_.at(slot)) {
    const auto end = im.first + image_span(shape, im.frames, im.grid_h, im.grid_w);
    if (pos + n <= im.first || pos >= end) continue;
    spans(im, pos, n, [&](uint32_t start, uint32_t src, uint32_t count) {
      if (rows.empty() && device_) rows = device_->encode(tower_, weights_, im, workers_);
      if (rows.empty()) rows = tower_.encode(im.pixels, im.grid_h, im.grid_w, workers_);
      const auto offset = start * stride;
      for (uint32_t i = 0; i < count * streams; ++i)
        std::copy_n(rows.data() + (src + i / streams) * width, width, stage_.data() + offset + i * width);
      copy(offset, stage_.data() + offset, count * stride * sizeof(uint16_t));
    });
    // Keep the projection for a split prompt and its shifted MTP pass. The final token is a delimiter.
    if (last_consumer && pos + n >= end - 1) std::vector<uint16_t>{}.swap(rows);
  }
}

}  // namespace engine::nemochonk
