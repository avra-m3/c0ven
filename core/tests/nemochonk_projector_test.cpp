// Bind a published projector without allocating device memory or reading any tensor payloads.
#include "models/nemochonk/gguf.h"
#include "models/nemochonk/vision.h"
#include "test_util.h"

using namespace engine;
using namespace engine::nemochonk;

int main() {
  const char *gguf = std::getenv("FLASH_NANO_MMPROJ");
  const char *checkpoint = std::getenv("FLASH_NANO_DIR");
  if (!gguf && !checkpoint) return test::skip("set FLASH_NANO_MMPROJ or FLASH_NANO_DIR");
  for (const auto *path : {gguf, checkpoint}) {
    if (!path) continue;
    Pixtral tower;
    const VisionPlan plan(path, tower);
    EXPECT(plan.tensors.size() == 276 && plan.bytes == 3339231232ull, "wrong Nano vision inventory");
    EXPECT(tower.layers.size() == 30, "layer count");
    if (path == gguf) {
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
      check(tower.layers.front().q, "v.blk.0.attn_q.weight");
      check(tower.layers.back().gate, "v.blk.29.ffn_gate.weight");
      check(tower.in, "mm.1.weight");
    }
  }
}
