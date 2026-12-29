// GGUF weights become the same Nano tensors before load, staging and disk misses. No cards needed.
#include <unistd.h>

#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gguf_writer.h"
#include "load/direct.h"
#include "load/gguf.h"
#include "models/nemochonk/gguf.h"
#include "test_util.h"

using namespace engine;
using namespace engine::nemochonk;

namespace {

void mxfp4_opt_in() {
  test::GgufWriter w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(1);
  w.put<uint64_t>(0);
  w.str("expert");
  w.put<uint32_t>(1);
  w.put<uint64_t>(32);
  w.put<uint32_t>(kGgufMxfp4);
  w.put<uint64_t>(0);
  w.b.resize((w.b.size() + 31) / 32 * 32 + 17);
  char path[] = "/tmp/nano-mxfp4.XXXXXX";
  int fd = mkstemp(path);
  EXPECT(fd >= 0 && write(fd, w.b.data(), w.b.size()) == ssize_t(w.b.size()), "write MXFP4 fixture");
  close(fd);
  try {
    GgufModel rejected(path);
    EXPECT(false, "MXFP4 accepted without opt-in");
  } catch (const std::runtime_error &e) {
    EXPECT(std::strstr(e.what(), "MXFP4"), "unexpected error: %s", e.what());
  }
  GgufModel model(path, GgufModel::Mxfp4::allow);
  unlink(path);
  EXPECT(model.tensor("expert").bytes == 17, "wrong MXFP4 block size");
}

void code_pairs() {
  unpack_gguf_mxfp4({});
  constexpr unsigned blocks = 1 << 16;
  std::vector<uint8_t> data(17 * blocks + 2, 0x5a);
  auto matrix = std::span(data).subspan(1, 17 * blocks);
  auto expected = data;
  for (unsigned i = 0; i < blocks; ++i) {
    matrix[17 * i] = expected[1 + 16 * blocks + i] = i & 255;
    for (unsigned j = 0; j < 8; ++j) {
      const uint8_t lo = i + j;
      const uint8_t hi = (i >> 8) + j;
      expected[1 + 16 * i + j] = lo;
      expected[1 + 16 * i + j + 8] = hi;
      matrix[17 * i + 1 + 2 * j] = (lo & 15) | (hi << 4);
      matrix[17 * i + 2 + 2 * j] = (lo >> 4) | (hi & 240);
    }
  }
  unpack_gguf_mxfp4(matrix);
  EXPECT(data == expected, "MXFP4 code, scale or guard differs");
}

void expert_layout() {
  std::array<uint8_t, 34> packed{};
  packed[0] = 127;
  packed[17] = 133;
  for (unsigned i = 0; i < 16; ++i) {
    packed[1 + i] = i | ((15 - i) << 4);
    packed[18 + i] = 0x11 * i;
  }
  auto check = [](std::span<const uint8_t> out) {
    EXPECT(out.size() == 34 && out[32] == 127 && out[33] == 133, "wrong scale plane");
    for (unsigned i = 0; i < 8; ++i) {
      const auto asc = 0x10 + 0x22 * i;
      EXPECT(out[i] == asc && out[8 + i] == 255 - asc && out[16 + i] == asc && out[24 + i] == asc,
             "wrong MXFP4 nibble order");
    }
  };
  char path[] = "/tmp/nano-gguf.XXXXXX";
  int fd = mkstemp(path);
  EXPECT(fd >= 0 && pwrite(fd, packed.data(), packed.size(), 17) == ssize_t(packed.size()), "write packed blocks");
  close(fd);
  DirectReader reader({path}, 2);
  unlink(path);
  DiskBacking backing(reader, 1, 4096, unpack_gguf_mxfp4);
  const std::vector<DiskSpan> request{{0, 17, packed.size()}};
  check(backing.acquire(request).part(0));
  check(backing.prefetch({request}).get().leases[0].part(0));
  bool failed = false;
  try {
    backing.prefetch({{{0, 17, 33}}}).get();
  } catch (const std::invalid_argument &) {
    failed = true;
  }
  EXPECT(failed, "accepted a partial GGML MXFP4 block");
  check(backing.acquire(request).part(0));
}

void trunk() {
  Weight w{QT_BF16, {72, 32}, {2, 64, 72 * 34}};
  w.transform = Transform::updates;
  w.storage = QT_Q8_0;
  for (int head = 0; head < 24; ++head) {
    for (int update = 0; update < 3; ++update) {
      auto s = gguf_slice(w, (head * 3 + update) * 64, 64);
      EXPECT(s.shard == 2 && s.bytes == 34 && s.offset == 64u + (head + update * 24u) * 34, "GDP update order");
    }
  }
  std::array<uint8_t, 34> input{0, 0x38, 2, 0xfc, 6};
  std::array<uint16_t, 32> result{};
  restore_trunk(w, input, {reinterpret_cast<uint8_t *>(result.data()), sizeof(result)});
  EXPECT(result[0] == 0x3f80 && result[1] == 0xc000 && result[2] == 0x4040, "Q8_0 to BF16");

  w = Weight{QT_BF16, {3}};
  w.storage = QT_F32;
  std::array<uint16_t, 3> logits{};
  auto restore = [&](Transform transform, const auto &source) {
    w.transform = transform;
    restore_trunk(w, {reinterpret_cast<const uint8_t *>(source.data()), sizeof(source)},
                  {reinterpret_cast<uint8_t *>(logits.data()), sizeof(logits)});
  };
  restore(Transform::retention, std::array{0.9f, 0.f, 0.f, 0.f, 0.95f, 0.f, 0.f, 0.f, 1.f});
  EXPECT(logits[0] == 0xc2c8 && logits[2] == 0x42c8, "diagonal retention");
  restore(Transform::read, std::array{0.25f, 0.5f, 0.75f});
  const auto read = logits;
  restore(Transform::write, std::array{0.5f, 1.f, 1.5f});
  EXPECT(read == logits && logits[1] == 0 && logits[0] == (logits[2] | 0x8000), "connection gates");
  restore(Transform::decay, std::array{-0.5f, -1.f, -2.f});
  EXPECT(logits[0] == 0xbf31 && logits[1] == 0 && logits[2] == 0x3f31, "GDP log decay");
}

}  // namespace

int main() {
  mxfp4_opt_in();
  code_pairs();
  expert_layout();
  trunk();
  if (const char *path = std::getenv("FLASH_NANO_GGUF")) {
    const char *draft = std::getenv("FLASH_NANO_GGUF_MTP");
    const auto weights = load_gguf(path, draft ? draft : "");
    EXPECT(weights.tensors.at("layers.5.experts.511.w2.weight").storage == kGgufMxfp4, "wrong expert encoding");
    EXPECT(weights.tensors.contains("mtp_linear.weight") == bool(draft), "wrong MTP selection");
  }
  return 0;
}
