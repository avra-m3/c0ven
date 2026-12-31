// Disjoint-lifetime scratch overlays shared by Qwen-family and Nano mixers.
#include "models/shared/scratch_layout.h"

#include <cstdint>
#include <vector>

using engine::shared::ScratchLayout;

namespace {

uint64_t qwen_attention_scratch(uint64_t rows, uint64_t context, uint32_t block, uint32_t width,
                                uint32_t local_heads, uint32_t head_dim, uint8_t *base = nullptr,
                                float **scores = nullptr, uint16_t **kh = nullptr, uint16_t **vh = nullptr) {
  const uint64_t blocks = (context / block + width - 1) / width;
  const uint64_t kv = context * local_heads * head_dim;
  float *sc = nullptr;
  uint16_t *k = nullptr, *v = nullptr;
  ScratchLayout L(base);
  L.overlay([&](auto &s) { s.take(sc, rows * blocks); },
            [&](auto &s) {
              s.take(k, kv);
              s.take(v, kv);
            });
  if (scores) *scores = sc;
  if (kh) *kh = k;
  if (vh) *vh = v;
  return L.bytes();
}

}  // namespace

int main() {
  constexpr uint64_t mib = 1ull << 20;
  if (qwen_attention_scratch(4352, 262144, 4, 2, 1, 256) != 544 * mib) return 1;
  if (qwen_attention_scratch(4352, 262144, 4, 1, 2, 256) != 1088 * mib) return 1;
  if (qwen_attention_scratch(4352, 4356, 4, 2, 1, 256) != 4352 * 545 * 4) return 1;

  // A small bucket at a larger capacity still sizes for both full FP16 heads.
  alignas(256) uint8_t region[128 * 1024];
  float *scores = nullptr;
  uint16_t *kh = nullptr, *vh = nullptr;
  const uint64_t bytes = qwen_attention_scratch(64, 128, 4, 2, 1, 256, region, &scores, &kh, &vh);
  if (bytes != sizeof(region)) return 1;
  if (reinterpret_cast<uint8_t *>(scores) != region) return 1;
  if (reinterpret_cast<uint8_t *>(kh) != region) return 1;
  if (reinterpret_cast<uint8_t *>(vh) != region + sizeof(region) / 2) return 1;

  // Nested overlays preserve preceding allocations and advance past the widest branch.
  uint32_t *live = nullptr;
  float *a = nullptr, *b = nullptr;
  uint16_t *c = nullptr;
  uint32_t *tail = nullptr;
  auto build = [&](uint8_t *base) {
    ScratchLayout L(base);
    L.take(live, 10);  // 40 B -> 256 B
    L.overlay(
        [&](auto &s) {
          s.take(a, 100);  // 400 B -> 512 B
          s.overlay([&](auto &n) { n.take(b, 64); }, [&](auto &n) { n.take(c, 512); });  // max(256, 1024)
        },
        [&](auto &s) {
          float *other = nullptr;
          s.take(other, 200);  // 800 B -> 1024 B
        });
    L.take(tail, 1);  // 4 B -> 256 B
    return L.bytes();
  };
  const uint64_t total = build(nullptr);
  if (total != 256 + 512 + 1024 + 256) return 1;
  std::vector<uint8_t> buf(total + 256);
  uint8_t *aligned = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(buf.data()) + 255) & ~uintptr_t(255));
  if (build(aligned) != total) return 1;
  if (reinterpret_cast<uint8_t *>(live) != aligned) return 1;
  if (reinterpret_cast<uint8_t *>(a) != aligned + 256) return 1;
  if (reinterpret_cast<uint8_t *>(b) != aligned + 768) return 1;
  if (reinterpret_cast<uint8_t *>(c) != aligned + 768) return 1;
  if (reinterpret_cast<uint8_t *>(tail) != aligned + 1792) return 1;
}
