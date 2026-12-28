// Unit tests for SafetensorsSource, DiskBacking (acquire + prefetch), and MXFP8 packing.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "load/backing.h"
#include "load/direct.h"
#include "load/mxfp8.h"
#include "load/safetensors.h"

namespace fs = std::filesystem;

namespace {

int fail(const char *msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg);
  return 1;
}

template <class Fn>
bool throws_any(Fn &&fn) {
  try {
    fn();
    return false;
  } catch (const std::exception &) {
    return true;
  }
}

void write_bytes(const fs::path &p, const std::string &s) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(s.data(), std::streamsize(s.size()));
}

void write_shard(const fs::path &p, const std::string &header_json, const std::string &payload) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  uint64_t len = header_json.size();
  out.write(reinterpret_cast<const char *>(&len), 8);
  out.write(header_json.data(), std::streamsize(header_json.size()));
  out.write(payload.data(), std::streamsize(payload.size()));
}

uint16_t f32_to_bf16(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }

int test_safetensors_loader(const fs::path &dir) {
  write_bytes(dir / "params.json", R"({"dim": 4})");
  const fs::path s1 = dir / "s1.safetensors";
  const fs::path s2 = dir / "s2.safetensors";
  const fs::path idx = dir / "consolidated.safetensors.index.json";

  // Valid two-shard layout.
  write_shard(s1, R"({"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})", std::string("ABCDEFGH", 8));
  write_shard(s2, R"({"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", std::string("WXYZ", 4));
  write_bytes(idx, R"({"metadata":{"total_size":12},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}})");

  engine::SafetensorsSource src(dir);
  auto st = src.read();
  if (st.paths.size() != 2 || st.tensors.size() != 2) return fail("valid read count");
  if (st.tensors.at("a").dtype != "BF16" || st.tensors.at("a").span.bytes != 8) return fail("valid tensor a");
  if (st.tensors.at("b").dtype != "U8" || st.tensors.at("b").span.bytes != 4) return fail("valid tensor b");

  // Nonmember shard path rejected.
  write_bytes(dir / "other.safetensors", "x");
  if (!throws_any([&] { engine::SafetensorsSource(dir / "other.safetensors").read(); }))
    return fail("nonmember shard should throw");

  // Path traversal in weight_map rejected.
  write_bytes(idx, R"({"metadata":{"total_size":8},"weight_map":{"a":"../s1.safetensors"}})");
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("path traversal should throw");

  // Truncated header rejected.
  write_bytes(idx, R"({"metadata":{"total_size":8},"weight_map":{"a":"s1.safetensors"}})");
  {
    std::ofstream out(s1, std::ios::binary | std::ios::trunc);
    uint64_t huge = 99999;
    out.write(reinterpret_cast<const char *>(&huge), 8);
    out.write("{}", 2);
  }
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("truncated header should throw");

  // Unsupported dtype rejected.
  write_shard(s1, R"({"a":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}})", std::string(8, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("unsupported dtype should throw");

  // Wrong byte length rejected.
  write_shard(s1, R"({"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,4]}})", std::string(8, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("wrong byte length should throw");

  // Gap between tensors rejected.
  write_bytes(idx, R"({"metadata":{"total_size":12},"weight_map":{"a":"s1.safetensors","b":"s1.safetensors"}})");
  write_shard(s1,
              R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[8,12]}})",
              std::string(12, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("gap should throw");

  // Overlap between tensors rejected.
  write_bytes(idx, R"({"metadata":{"total_size":8},"weight_map":{"a":"s1.safetensors","b":"s1.safetensors"}})");
  write_shard(s1,
              R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}})",
              std::string(8, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("overlap should throw");

  // Trailing bytes rejected.
  write_bytes(idx, R"({"metadata":{"total_size":10},"weight_map":{"a":"s1.safetensors"}})");
  write_shard(s1, R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", std::string(10, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("trailing bytes should throw");

  // Misindexed tensor rejected.
  write_bytes(idx, R"({"metadata":{"total_size":4},"weight_map":{"a":"s1.safetensors"}})");
  write_shard(s1, R"({"wrong":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", std::string(4, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("misindexed tensor should throw");

  // Incomplete index (total_size mismatch) rejected.
  write_bytes(idx, R"({"metadata":{"total_size":99},"weight_map":{"a":"s1.safetensors"}})");
  write_shard(s1, R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", std::string(4, '\0'));
  if (!throws_any([&] { engine::SafetensorsSource(dir).read(); })) return fail("incomplete index should throw");

  return 0;
}

int test_disk_backing_and_prefetch(const fs::path &dir) {
  const fs::path f0 = dir / "disk0.bin";
  const fs::path f1 = dir / "disk1.bin";
  std::string data0(8192, '\0'), data1(8192, '\0');
  for (size_t i = 0; i < data0.size(); ++i) {
    data0[i] = char((i * 7 + 3) & 0xff);
    data1[i] = char((i * 13 + 5) & 0xff);
  }
  write_bytes(f0, data0);
  write_bytes(f1, data1);

  engine::DirectReader reader({f0.string(), f1.string()}, /*threads=*/2);

  // Constructor validation.
  if (!throws_any([&] { engine::DiskBacking b(reader, 0, 8192); })) return fail("zero slots should throw");
  if (!throws_any([&] { engine::DiskBacking b(reader, 1, 0); })) return fail("zero slot_bytes should throw");
  if (!throws_any([&] { engine::DiskBacking b(reader, 1, 4097); })) return fail("unaligned slot_bytes should throw");

  engine::DiskBacking backing(reader, /*slots=*/2, /*slot_bytes=*/16384);
  if (backing.capacity() != 2) return fail("capacity mismatch");

  // Empty lease throws on part().
  engine::DiskBacking::Lease empty;
  if (!throws_any([&] { (void)empty.part(0); })) return fail("empty lease part should throw");

  // Empty spans rejected.
  std::vector<engine::DiskSpan> no_spans;
  if (!throws_any([&] { (void)backing.acquire(no_spans); })) return fail("empty spans should throw");

  // Acquire across two shards at unaligned offsets.
  std::vector<engine::DiskSpan> req0 = {{0, 17, 100}, {1, 4100, 200}};
  auto lease0 = backing.acquire(req0);
  auto p0 = lease0.part(0);
  auto p1 = lease0.part(1);
  if (p0.size() != 100 || std::memcmp(p0.data(), data0.data() + 17, 100) != 0) return fail("acquire part 0 mismatch");
  if (p1.size() != 200 || std::memcmp(p1.data(), data1.data() + 4100, 200) != 0)
    return fail("acquire part 1 mismatch");
  if (!throws_any([&] { (void)lease0.part(2); })) return fail("out-of-range part should throw");

  // Exhausting all 2 slots throws without waiting.
  auto lease1 = backing.acquire(std::vector<engine::DiskSpan>{{0, 500, 64}});
  if (!throws_any([&] { (void)backing.acquire(std::vector<engine::DiskSpan>{{0, 0, 64}}); }))
    return fail("exhausted backing should throw");

  // Release both slots, then test prefetch batching in order.
  lease0 = {};
  lease1 = {};
  std::vector<std::vector<engine::DiskSpan>> batch_req = {
      {{0, 1024, 256}},
      {{1, 2048, 128}, {0, 4096, 64}},
  };
  auto batch = backing.prefetch(std::move(batch_req)).get();
  if (batch.leases.size() != 2) return fail("prefetch lease count");
  if (std::memcmp(batch.leases[0].part(0).data(), data0.data() + 1024, 256) != 0)
    return fail("prefetch lease 0 mismatch");
  if (std::memcmp(batch.leases[1].part(0).data(), data1.data() + 2048, 128) != 0)
    return fail("prefetch lease 1 part 0 mismatch");
  if (std::memcmp(batch.leases[1].part(1).data(), data0.data() + 4096, 64) != 0)
    return fail("prefetch lease 1 part 1 mismatch");

  return 0;
}

int test_packing() {
  // Decode every finite E4M3FN code independently, then recover its original byte.
  std::vector<uint16_t> weights(256);
  std::vector<float> scales(8);
  for (int i = 0; i < 256; ++i) {
    const int e = (i >> 3) & 15, m = i & 7, shift = i / 32 - 3;
    scales[i / 32] = std::ldexp(1.f, shift);
    const float value = std::ldexp(float((e ? 8 : 0) + m), shift + std::max(1, e) - 10);
    weights[i] = f32_to_bf16(i < 128 ? value : -value);
  }
  const std::span source(reinterpret_cast<const uint8_t *>(weights.data()), weights.size() * 2);
  const std::span qscale(reinterpret_cast<const uint8_t *>(scales.data()), scales.size() * 4);
  std::vector<uint8_t> codes(256), exponents(8);
  engine::mxfp8_pack(source, qscale, codes, exponents);
  for (int i = 0; i < 256; ++i) {
    // Values just past the finite range saturate without emitting a NaN.
    if (codes[i] != i - ((i & 127) == 127)) return fail("wrong E4M3FN code");
    if (exponents[i / 32] != 124 + i / 32) return fail("wrong UE8M0 scale");
  }
  codes.pop_back();
  if (!throws_any([&] { engine::mxfp8_pack(source, qscale, codes, exponents); })) return fail("short MXFP8 codes");
  return 0;
}

int test_mxfp8() {
  // Valid 32-weight block with scale = 2.0f (exponent 128).
  // E4M3FN max magnitude is 1.75 * 2^8 = 448; with scale 2.0 -> limit = 896.
  std::vector<uint16_t> w(32, f32_to_bf16(0.0f));
  w[0] = f32_to_bf16(1.5f);      // exact in E4M3FN
  w[1] = f32_to_bf16(-3.0f);     // exact negative
  w[2] = f32_to_bf16(1000.0f);   // clamps to 896.0f
  w[3] = f32_to_bf16(-1000.0f);  // clamps to -896.0f
  w[4] = f32_to_bf16(1.0625f);   // midpoint between 1.0 and 1.125 -> ties to even (1.0)
  float sc = 2.0f;
  std::vector<uint8_t> wbytes(64), sbytes(4);
  std::memcpy(wbytes.data(), w.data(), 64);
  std::memcpy(sbytes.data(), &sc, 4);

  engine::mxfp8_roundtrip(wbytes, sbytes);
  std::memcpy(w.data(), wbytes.data(), 64);
  if (bf16_to_f32(w[0]) != 1.5f) return fail("mxfp8 exact value");
  if (bf16_to_f32(w[1]) != -3.0f) return fail("mxfp8 exact negative");
  if (bf16_to_f32(w[2]) != 896.0f) return fail("mxfp8 positive clamp");
  if (bf16_to_f32(w[3]) != -896.0f) return fail("mxfp8 negative clamp");
  if (bf16_to_f32(w[4]) != 1.0f) return fail("mxfp8 ties-to-even");

  // Incomplete block rejected.
  std::vector<uint8_t> short_w(32, 0);
  if (!throws_any([&] { engine::mxfp8_roundtrip(short_w, sbytes); })) return fail("incomplete block should throw");

  // Non-power-of-two scale rejected.
  float bad_sc = 3.0f;
  std::memcpy(sbytes.data(), &bad_sc, 4);
  if (!throws_any([&] { engine::mxfp8_roundtrip(wbytes, sbytes); })) return fail("non-pow2 scale should throw");

  // Negative scale rejected.
  float neg_sc = -2.0f;
  std::memcpy(sbytes.data(), &neg_sc, 4);
  if (!throws_any([&] { engine::mxfp8_roundtrip(wbytes, sbytes); })) return fail("negative scale should throw");

  // Nonfinite BF16 weight rejected.
  std::memcpy(sbytes.data(), &sc, 4);
  uint16_t inf_bf16 = 0x7f80u;
  std::memcpy(wbytes.data(), &inf_bf16, 2);
  if (!throws_any([&] { engine::mxfp8_roundtrip(wbytes, sbytes); })) return fail("nonfinite weight should throw");

  return 0;
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / "c0ven_safetensors_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  int rc = test_safetensors_loader(tmp);
  if (!rc) rc = test_disk_backing_and_prefetch(tmp);
  if (!rc) rc = test_mxfp8();
  if (!rc) rc = test_packing();
  fs::remove_all(tmp, ec);
  if (!rc) std::puts("PASS");
  return rc;
}
