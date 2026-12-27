#include "models/nemochonk/vision.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "load/safetensors.h"
#include "models/nemochonk/rows.h"
#include "models/shared/vision_weights.h"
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

}  // namespace

Vision::Vision(ze::Runtime &rt, HostPool &pool, const Options &opt, [[maybe_unused]] uint64_t slot_bytes)
    : workers_(opt.cpu_threads ? opt.cpu_threads - 1 : 0), images_(opt.slots) {
  SafetensorsSource source(opt.vision_path);
  check(source.params);
  const auto files = source.read();
  std::vector<std::pair<Pixtral::Weight *, DiskSpan>> plan;
  uint64_t total = 0, largest = 0;
  auto bind = [&](Pixtral::Weight &dst, const std::string &name, const std::vector<uint64_t> &dims) {
    const auto it = files.tensors.find(name + ".weight");
    if (it == files.tensors.end() || it->second.dtype != "BF16" || it->second.shape != dims)
      throw std::invalid_argument("expected Nano vision BF16 tensor with published shape: " + name);
    const auto span = it->second.span;
    plan.emplace_back(&dst, span);
    total += span.bytes;
    largest = std::max(largest, DirectReader::span(span.offset, span.bytes));
  };
  auto &t = tower_;
  const auto d = t.width, h = t.hidden, e = t.output;
  bind(t.conv, "vision_encoder.patch_conv", {d, 3, t.patch, t.patch});
  bind(t.pre, "vision_encoder.ln_pre", {d});
  t.layers.resize(30);
  for (size_t i = 0; i < t.layers.size(); ++i) {
    auto &l = t.layers[i];
    const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
    bind(l.attn_norm, p + "attention_norm", {d});
    bind(l.q, p + "attention.wq", {d, d});
    bind(l.k, p + "attention.wk", {d, d});
    bind(l.v, p + "attention.wv", {d, d});
    bind(l.out, p + "attention.wo", {d, d});
    bind(l.ffn_norm, p + "ffn_norm", {d});
    bind(l.gate, p + "feed_forward.w1", {h, d});
    bind(l.up, p + "feed_forward.w3", {h, d});
    bind(l.down, p + "feed_forward.w2", {d, h});
  }
  bind(t.post, "pre_mm_projector_norm", {d});
  bind(t.merger, "patch_merger.merging_layer", {d, d * 4});
  bind(t.in, "vision_language_adapter.w_in", {e, d});
  bind(t.out, "vision_language_adapter.w_out", {e, e});

  uint64_t budget = 0;
#ifdef ENGINE_STREAM_VISION_WEIGHTS
  budget = shared::vision_budget(pool, opt, slot_bytes, 4ull << 30);
#endif
  auto *dst = shared::vision_slab(pool, budget, total);
  if (!dst) {
    fallback_ = aligned_buffer(total);
    dst = fallback_.get();
  }
  DirectReader reader(files.paths);
  auto bounce = aligned_buffer(largest);
  for (const auto &[address, span] : plan) {
    std::memcpy(dst, reader.read(span.shard, span.offset, span.bytes, bounce.get()), span.bytes);
    *address = reinterpret_cast<const ggml_bf16_t *>(dst);
    dst += span.bytes;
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
