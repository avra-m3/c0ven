#include "nemochonk_hash.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

extern "C" {
#include "sha256/sha256.h"
}

#include "load/direct.h"
#include "models/nemochonk/residency.h"
#include "models/nemochonk/weights.h"
#include "ze/ze.h"

namespace engine::nemochonk {
namespace {

using Digest = std::array<uint8_t, SHA256_DIGEST_SIZE>;

Digest finish(sha256_t &hash) {
  Digest result;
  sha256_final(&hash, result.data());
  return result;
}

std::string hex(const Digest &digest) {
  constexpr char digits[] = "0123456789abcdef";
  std::string s;
  for (auto byte : digest) {
    s += digits[byte >> 4];
    s += digits[byte & 15];
  }
  return s;
}

// Independent E4M3FN grid in floating point. The smallest spacing is 2^-9.
void reference_fp8(uint8_t *src, const uint8_t *scales, size_t bytes) {
  for (size_t i = 0; i < bytes; i += 2) {
    float scale;
    uint16_t b;
    std::memcpy(&scale, scales + i / 64 * 4, 4);
    std::memcpy(&b, src + i, 2);
    float x = std::clamp(std::bit_cast<float>(uint32_t(b) << 16) / scale, -448.f, 448.f);
    int exp;
    std::frexp(x, &exp);
    float step = std::ldexp(1.f, std::max(-9, exp - 4));
    b = std::bit_cast<uint32_t>(std::nearbyint(x / step) * step * scale) >> 16;
    std::memcpy(src + i, &b, 2);
  }
}

void verify_trunk(ze::List &copy, const Weights &weights, Residency &loaded) {
  constexpr uint64_t chunk = 16 << 20;
  auto disk = aligned_buffer(chunk + 2 * DirectReader::kAlign);
  auto gpu = aligned_buffer(chunk);
  auto scales = aligned_buffer(chunk / 16 + 2 * DirectReader::kAlign);
  uint64_t count = 0, bytes = 0;
  for (const auto &[name, weight] : weights.tensors) {
    if (weight.scale) continue;
    const auto *data = loaded.trunk.at(name);
    const auto &span = weight.data;
    for (uint64_t pos = 0; pos < span.bytes; pos += chunk) {
      const auto n = std::min(chunk, span.bytes - pos);
      copy.copy(gpu.get(), data + pos, n);
      copy.synchronize();
      const auto *src = loaded.reader().read(span.shard, span.offset + pos, n, disk.get());
      if (weight.qscale) {
        const auto &q = *weight.qscale;
        const auto *s = loaded.reader().read(q.shard, q.offset + pos / 16, n / 16, scales.get());
        reference_fp8(disk.get() + (src - disk.get()), s, n);
      }
      if (std::memcmp(src, gpu.get(), n))
        throw std::runtime_error("trunk mismatch: " + name + " chunk at " + std::to_string(pos));
    }
    ++count;
    bytes += span.bytes;
  }
  if (count != loaded.trunk.size()) throw std::runtime_error("unexpected trunk tensors");
  std::cout << "trunk tensors=" << count << " bytes=" << bytes << '\n';
}

void verify_tier(ze::List &copy, const Weights &weights, Residency &loaded, Tier tier) {
  std::vector<const ResidentExpert *> experts;
  for (const auto &e : loaded.experts)
    if (e.tier == tier) experts.push_back(&e);
  std::sort(experts.begin(), experts.end(), [](auto a, auto b) {
    return std::tie(a->layer, a->id) < std::tie(b->layer, b->id);
  });

  constexpr size_t batch = 8, slot = 4 << 20;
  auto disk = aligned_buffer(batch * slot);
  auto gpu = aligned_buffer(batch * slot);
  struct Check {
    std::string name;
    std::array<DiskSpan, 4> parts;
    size_t bytes;
    Digest source, resident;
  };
  std::array<Check, batch> checks;
  sha256_t source, resident;
  sha256_init(&source);
  sha256_init(&resident);
  uint64_t bytes = 0;
  auto &reader = loaded.reader();
  for (size_t start = 0; start < experts.size(); start += batch) {
    const auto n = std::min(batch, experts.size() - start);
    for (size_t i = 0; i < n; ++i) {
      const auto &e = *experts[start + i];
      auto &c = checks[i];
      c.name = "layers." + std::to_string(e.layer) + ".experts." + std::to_string(e.id);
      const auto &w1 = weights.tensors.at(c.name + ".w1.weight");
      const auto &w2 = weights.tensors.at(c.name + ".w2.weight");
      c.parts = {w1.data, w1.scale.value(), w2.data, w2.scale.value()};
      c.bytes = 0;
      for (const auto &p : c.parts) {
        if (p.bytes > slot - c.bytes || DirectReader::span(p.offset, p.bytes) > slot)
          throw std::runtime_error("expert exceeds verification slot: " + c.name);
        c.bytes += p.bytes;
      }
      if (!e.data) throw std::runtime_error("missing resident data: " + c.name);
    }
    if (tier == Tier::gpu) {
      for (size_t i = 0; i < n; ++i)
        copy.copy(gpu.get() + i * slot, experts[start + i]->data, checks[i].bytes);
      copy.synchronize();
    }
    reader.pool().run(n, [&](uint64_t i) {
      auto &c = checks[i];
      const auto *dst = tier == Tier::gpu ? gpu.get() + i * slot : experts[start + i]->data;
      sha256_t hash;
      sha256_init(&hash);
      size_t pos = 0;
      for (const auto &p : c.parts) {
        const auto *src = reader.read_one(p.shard, p.offset, p.bytes, disk.get() + i * slot);
        if (std::memcmp(src, dst + pos, p.bytes))
          throw std::runtime_error("expert mismatch: " + c.name + " part at " + std::to_string(pos));
        sha256_update(&hash, src, p.bytes);
        pos += p.bytes;
      }
      c.source = finish(hash);
      sha256_hash(c.resident.data(), dst, c.bytes);
      if (c.source != c.resident) throw std::runtime_error("expert SHA256 mismatch: " + c.name);
    });
    for (size_t i = 0; i < n; ++i) {
      const auto &c = checks[i];
      sha256_update(&source, c.source.data(), c.source.size());
      sha256_update(&resident, c.resident.data(), c.resident.size());
      bytes += c.bytes;
    }
  }
  std::cout << "tier=" << (tier == Tier::gpu ? "gpu" : "host") << " experts=" << experts.size()
            << " bytes=" << bytes << " source_sha256=" << hex(finish(source))
            << " resident_sha256=" << hex(finish(resident)) << '\n';
}

}  // namespace

void verify_projections(ze::Runtime &rt, const Weights &weights, Residency &loaded, const std::filesystem::path &file) {
  std::ifstream in(file);
  std::map<std::string, std::string> expected;
  for (std::string name, hash; in >> name >> hash;)
    if (!expected.emplace(name, hash).second) throw std::runtime_error("duplicate HF projection");
  if (expected.size() != 96) throw std::runtime_error("missing HF projection hashes");
  ze::List copy(rt, 0, ze::List::immediate, true);
  constexpr uint64_t chunk = 16 << 20;
  auto buf = aligned_buffer(chunk);
  uint64_t bytes = 0;
  for (const auto &[name, weight] : weights.tensors) {
    if (!weight.qscale) continue;
    sha256_t hash;
    sha256_init(&hash);
    for (uint64_t pos = 0; pos < weight.data.bytes; pos += chunk) {
      const auto n = std::min(chunk, weight.data.bytes - pos);
      copy.copy(buf.get(), loaded.trunk.at(name) + pos, n);
      copy.synchronize();
      sha256_update(&hash, buf.get(), n);
      bytes += n;
    }
    if (hex(finish(hash)) != expected.at(name)) throw std::runtime_error("HF MXFP8 mismatch: " + name);
    expected.erase(name);
  }
  if (!expected.empty()) throw std::runtime_error("unverified HF projection");
  std::cout << "HF MXFP8 SHA256 matched 96 resident projections bytes=" << bytes << '\n';
}

void verify_resident(ze::Runtime &rt, const Weights &weights, Residency &loaded) {
  ze::List copy(rt, 0, ze::List::immediate, true);
  verify_trunk(copy, weights, loaded);
  verify_tier(copy, weights, loaded, Tier::gpu);
  verify_tier(copy, weights, loaded, Tier::host);
}

}  // namespace engine::nemochonk
