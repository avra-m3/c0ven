// The same MXFP4 tiles as the host emulation, including a partial last eight-row block and a draft tile.
#include <algorithm>
#include <iterator>

#include "nemochonk_products.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

void check_products(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  using P = nano_ref::Products;
  const P p;
  auto copy = [&]<class T, size_t N>(const T (&values)[N]) {
    auto *dst = static_cast<T *>(rt.alloc_host(sizeof(values)));
    std::copy_n(values, N, dst);
    return dst;
  };
  auto *tiles = copy(p.tiles);
  auto *packed = copy(p.packed);
  auto *x = copy(p.x);
  auto *asg = copy(p.asg);
  auto *count = static_cast<uint32_t *>(rt.alloc_host(sizeof(uint32_t)));
  *count = std::size(p.tiles);
  const uint64_t stride = P::bytes, offset = 0;
  auto *y = static_cast<float *>(rt.alloc_host(P::rows * P::n * sizeof(float)));
  auto *scatter = static_cast<float *>(rt.alloc_host(P::rows * P::n * sizeof(float)));
  auto *activated = static_cast<ggml_fp16_t *>(rt.alloc_host(P::rows * P::n * sizeof(ggml_fp16_t)));
  auto kernel = [&](const char *name) { return lib.get(0, "moe_mxfp4", name); };
  list.launch(kernel("moe_mxfp4_t"), {packed, stride, offset, tiles, count, P::n, P::k, x, y}, P::n / 64, *count, 1, 64);
  list.launch(kernel("moe_mxfp4_w1_act"), {packed, stride, offset, tiles, count, P::n, P::k, x, activated},
              P::n / 128, *count, 1, 128);
  list.launch(kernel("moe_mxfp4_w2_scatter"), {packed, stride, offset, tiles, count, P::n, P::k, x, asg, scatter},
              P::n / 128, *count, 1, 128);
  list.synchronize();
  for (unsigned r = 0; r < P::rows; ++r)
    for (unsigned c = 0; c < P::n; ++c) {
      const auto j = r * P::n + c;
      EXPECT(y[j] == p.y[j] && scatter[asg[r] * P::n + c] == p.y[j], "MXFP4 tile row %u col %u", r, c);
      const double z = 16 * std::tanh(std::max(p.y[j], 0.) / 16);
      const int expected = ggml_fp32_to_fp16(z * z);
      EXPECT(std::abs(int(activated[j]) - expected) <= 1, "MXFP4 activation row %u col %u", r, c);
    }
  MoeGroup group[] = {{0, 1, {0}}, {1, 4, {7, 19, 34, 35}}, {0, 2, {36, 44}}};
  auto *groups = copy(group);
  std::fill_n(y, p.y.size(), NAN);
  list.launch(kernel("moe_mxfp4_g"), {packed, stride, offset, groups, count, P::n, P::k, x, y},
              P::n / MOE_WG_ROWS, *count, 1, 128);
  list.synchronize();
  for (auto g : group)
    for (unsigned i = 0; i < g.n; ++i)
      for (unsigned c = 0; c < P::n; ++c) {
        const auto j = g.asg[i] * P::n + c;
        EXPECT(y[j] == p.y[j], "MXFP4 group row %u col %u", g.asg[i], c);
      }
  uint32_t ids[] = {1, 0, 0}, slots[] = {1, 0};
  auto *choice = copy(ids), *map = copy(slots);
  auto *mask = static_cast<uint8_t *>(rt.alloc_host(sizeof(ids)));
  list.launch(kernel("moe_draft_tiles"), {choice, map, 3u, mask, count, asg, tiles}, 1, 1, 1, 128);
  list.launch(kernel("moe_mxfp4_w2_scatter"), {packed, stride, offset, tiles, count, P::n, P::k, x, asg, scatter},
              P::n / 128, 3, 1, 128);
  list.synchronize();
  EXPECT(*count == 3, "draft tile count %u", *count);
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT(!mask[i] && asg[i] == i && tiles[i].slot == slots[ids[i]] && tiles[i].count == 1, "draft tile %u", i);
    for (unsigned c = 0; c < P::n; ++c)
      EXPECT(scatter[i * P::n + c] == p.y[i * P::n + c], "draft row %u col %u", i, c);
  }
  rt.free(choice);
  rt.free(map);
  rt.free(mask);
  for (void *ptr : {(void *)groups, (void *)tiles, (void *)packed, (void *)x, (void *)asg, (void *)count, (void *)y,
                    (void *)scatter, (void *)activated})
    rt.free(ptr);
}
