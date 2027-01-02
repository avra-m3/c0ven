// Bind a sparse GGUF or a published projector without reading tensor payloads.
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "gguf_writer.h"
#include "models/nemochonk/gguf.h"
#include "models/nemochonk/vision.h"
#include "test_util.h"

using namespace engine;
using namespace engine::nemochonk;

namespace {

enum class Fault { none, missing_mean, scalar_std, quantized_patch, transposed };

// The reader checks the full file extent, but the load plan needs only its header.
void write_projector(int fd, Fault fault) {
  test::GgufWriter w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(276);
  w.put<uint64_t>(fault == Fault::missing_mean ? 16 : 17);
  auto text = [&](const char *key, const char *value) {
    w.str(key);
    w.put<uint32_t>(8);
    w.str(value);
  };
  auto number = [&](const char *key, uint32_t value) {
    w.str(key);
    w.put<uint32_t>(4);
    w.put(value);
  };
  auto rgb = [&](const char *key, const float (&values)[3]) {
    w.str(key);
    w.put<uint32_t>(9);  // array of f32
    w.put<uint32_t>(6);
    w.put<uint64_t>(3);
    for (auto x : values) w.put(x);
  };
  text("general.architecture", "clip");
  text("general.type", "mmproj");
  text("clip.projector_type", "pixtral");
  number("clip.has_vision_encoder", 1);
  number("clip.vision.block_count", 30);
  number("clip.vision.attention.head_count", 16);
  number("clip.vision.embedding_length", 2048);
  number("clip.vision.feed_forward_length", 6144);
  number("clip.vision.projection_dim", 3072);
  number("clip.vision.spatial_merge_size", 2);
  number("clip.vision.image_size", 1540);
  number("clip.vision.patch_size", 14);
  number("clip.rope.freq_base", 10000);
  number("clip.use_silu", 1);
  w.str("clip.vision.attention.layer_norm_epsilon");
  w.put<uint32_t>(6);
  w.put(1e-5f);
  if (fault != Fault::missing_mean) rgb("clip.vision.image_mean", Pixtral::means);
  if (fault == Fault::scalar_std) number("clip.vision.image_std", 1);
  else rgb("clip.vision.image_std", Pixtral::stds);

  uint64_t offset = 0;
  auto tensor = [&](const std::string &name, std::initializer_list<uint64_t> shape, uint32_t type = QT_BF16) {
    w.str(name + ".weight");
    w.put<uint32_t>(shape.size());
    uint64_t n = 1;
    for (auto dim : shape) {
      w.put(dim);
      n *= dim;
    }
    w.put(type);
    w.put(offset);
    offset += ggml_type_bytes(type, n);
  };
  tensor("v.patch_embd", {14, 14, 3, 2048}, fault == Fault::quantized_patch ? QT_Q8_0 : QT_F16);
  tensor("v.pre_ln", {2048}, QT_F32);
  for (unsigned i = 0; i < 30; ++i) {
    const auto prefix = "v.blk." + std::to_string(i) + ".";
    for (auto norm : {"ln1", "ln2"}) tensor(prefix + norm, {2048});
    for (auto matrix : {"attn_q", "attn_k", "attn_v", "attn_out"}) tensor(prefix + matrix, {2048, 2048}, QT_Q8_0);
    for (auto matrix : {"ffn_up", "ffn_gate"}) tensor(prefix + matrix, {2048, 6144});
    tensor(prefix + "ffn_down", {6144, 2048});
  }
  tensor("mm.input_norm", {2048});
  tensor("mm.patch_merger", {8192, 2048});
  if (fault == Fault::transposed) tensor("mm.1", {3072, 2048});
  else tensor("mm.1", {2048, 3072});
  tensor("mm.2", {3072, 3072});
  EXPECT(pwrite(fd, w.b.data(), w.b.size(), 0) == ssize_t(w.b.size()), "write projector header");
  EXPECT(ftruncate(fd, (w.b.size() + 31) / 32 * 32 + offset) == 0, "size projector");
}

void check_projector(const char *path, bool gguf) {
  Pixtral tower;
  const VisionPlan plan(path, tower);
  EXPECT(plan.tensors.size() == 276 && plan.bytes == 3339231232ull, "wrong Nano vision inventory");
  EXPECT(tower.layers.size() == 30, "layer count");
  if (!gguf) return;
  const GgufModel file(path);
  auto check = [&](Pixtral::Weight &address, const char *key) {
    const auto it = std::find_if(plan.tensors.begin(), plan.tensors.end(),
                                 [&](const auto &item) { return item.first == &address; });
    EXPECT(it != plan.tensors.end(), "missing %s", key);
    const auto &weight = it->second;
    const auto &source = file.tensor(key);
    EXPECT(weight.transform == Transform::direct && weight.storage == source.type, "conversion for %s", key);
    EXPECT(weight.data.offset == source.offset && weight.data.bytes == source.bytes, "range of %s", key);
  };
  check(tower.conv, "v.patch_embd.weight");
  check(tower.pre, "v.pre_ln.weight");
  check(tower.layers.front().q, "v.blk.0.attn_q.weight");
  check(tower.layers.back().gate, "v.blk.29.ffn_gate.weight");
  check(tower.in, "mm.1.weight");
}

}  // namespace

int main() {
  char path[] = "/tmp/nano-projector.XXXXXX";
  const int fd = mkstemp(path);
  EXPECT(fd >= 0, "create projector");
  write_projector(fd, Fault::none);
  check_projector(path, true);
  auto reject = [&](Fault fault, const char *key) {
    write_projector(fd, fault);
    try {
      Pixtral tower;
      VisionPlan plan(path, tower);
      EXPECT(false, "accepted invalid %s", key);
    } catch (const std::invalid_argument &e) {
      EXPECT(std::string(e.what()).find(key) != std::string::npos, "missing %s in %s", key, e.what());
    }
  };
  reject(Fault::missing_mean, "clip.vision.image_mean");
  reject(Fault::scalar_std, "clip.vision.image_std");
  reject(Fault::quantized_patch, "v.patch_embd.weight");
  reject(Fault::transposed, "mm.1.weight");
  close(fd);
  unlink(path);

  if (const char *gguf = std::getenv("FLASH_NANO_MMPROJ"); gguf && *gguf) check_projector(gguf, true);
  if (const char *dir = std::getenv("FLASH_NANO_DIR"); dir && *dir) check_projector(dir, false);
}
