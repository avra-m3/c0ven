// Compare both cards with a one-card trunk capture and the original MXFP4 planes.
// The capture is the concatenation of trunk payloads in name order, without padding.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

#include "models/nemochonk/placement.h"
#include "quant.h"
#include "ze/ze.h"

namespace {
using namespace engine;
using namespace engine::nemochonk;
constexpr size_t layers = 28, ids = 512;
constexpr uint64_t tile = 8 << 20, codes = 4096 * 768 / 2, scales = codes / 16, half = codes + scales;
using Coverage = std::bitset<layers * ids>;

void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

struct Manifest {
  uint64_t trunk, gpu, host, disk;
  std::vector<LayerPlan> plan;
  std::vector<SplitTensor> split;
};

Manifest read_manifest(const char *path) {
  std::ifstream in(path);
  Manifest m;
  require(bool(in >> m.trunk >> m.gpu >> m.host >> m.disk), "missing plan totals");
  m.plan.resize(layers);
  std::vector<uint32_t> counts;
  for (auto &p : m.plan) {
    require(bool(in >> p.layer >> p.gpu >> p.host >> p.disk), "missing layer");
    for (size_t i = 0; i < ids; ++i) require(bool(in >> counts.emplace_back()), "missing routing count");
  }
  apply_placement(m.plan, counts);
  std::set<std::string> names;
  SplitTensor s;
  while (in >> s.name) {
    require(bool(in >> s.rows >> s.row_bytes >> s.stride), "incomplete slice: " + s.name);
    require(names.insert(s.name).second, "duplicate slice: " + s.name);
    m.split.push_back(s);
  }
  require(in.eof() && !in.bad() && !m.split.empty(), "invalid split manifest");
  return m;
}

void capture(ze::Runtime &rt, const Weights &w, std::vector<LayerPlan> plan, const char *path) {
  require(rt.ncards() == 1, "reference needs one visible GPU");
  for (auto &p : plan) p = {p.layer, 0, 0, ids};
  Residency load(rt, w, plan);
  ze::List queue(rt, 0, ze::List::immediate, true);
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  std::vector<uint8_t> buf(tile);
  uint64_t total = 0;
  for (const auto &[name, ptr] : load.trunk) {
    const auto bytes = w.tensors.at(name).data.bytes;
    for (uint64_t pos = 0; pos < bytes; pos += tile) {
      const auto n = std::min(tile, bytes - pos);
      queue.copy(buf.data(), ptr + pos, n);
      queue.synchronize();
      out.write(reinterpret_cast<const char *>(buf.data()), n);
    }
    total += bytes;
  }
  out.close();
  std::cout << "reference_B=" << total << " tensors=" << load.trunk.size() << '\n';
}

void compare(const uint8_t *actual, const uint8_t *expected, uint64_t n, const std::string &name,
             uint32_t card, uint64_t pos) {
  if (!std::memcmp(actual, expected, n)) return;
  const auto diff = std::mismatch(actual, actual + n, expected);
  throw std::runtime_error(name + " card=" + std::to_string(card) +
                           " mismatch at byte " + std::to_string(pos + (diff.first - actual)));
}

// Derive the reference layout from native shapes and projection roles, independent of the manifest.
enum class Layout { replica, rows, columns };

Layout layout(const std::string &name, const Weight &t) {
  if (name == "tok_embeddings.weight" || name == "mtp_linear.weight" ||
      name.ends_with(".attention.wo.weight") || name.ends_with(".w2.weight"))
    return Layout::columns;
  if (name == "output.weight" || name.ends_with(".w1.weight")) return Layout::rows;
  if (name.find(".attention.") == std::string::npos || name.find(".indexer.") != std::string::npos ||
      name.ends_with(".o_norm.weight")) return Layout::replica;
  // Single-head K and V are shared. GDP has separate heads on each card.
  if ((name.ends_with(".wk.weight") || name.ends_with(".wv.weight")) && t.shape.front() == 256)
    return Layout::replica;
  return Layout::rows;
}

using Queues = std::array<ze::List *, 2>;

uint64_t check_trunk(const Weights &w, const Residency &load, Queues queues, std::ifstream &in, bool draft) {
  in.exceptions(std::ios::failbit | std::ios::badbit);
  std::vector<uint8_t> ref(tile), actual(tile);
  uint64_t total = 0;
  require(load.trunk.size() == load.trunk1.size() &&
              load.trunk.size() + (layers * ids + load.draft_experts.size()) * 2 == w.tensors.size(),
          "incomplete trunk");
  for (const auto &[name, ptr] : load.trunk) {
    if (name.starts_with("mtp_") != draft) continue;
    const auto &t = w.tensors.at(name);
    const std::array cards{ptr, load.trunk1.at(name)};
    require(t.type != QT_MXFP4 && cards[0] && cards[1] && cards[0] != cards[1], "bad trunk: " + name);
    const auto kind = layout(name, t);
    const auto bytes = t.data.bytes;
    total += kind == Layout::replica ? bytes : bytes / 2;
    const auto stride = kind == Layout::columns ? bytes / t.shape.front() : 1;
    require(stride && stride <= tile && bytes % stride == 0, "bad row: " + name);
    for (uint64_t pos = 0; pos < bytes;) {
      const auto n = std::min(tile / stride * stride, bytes - pos);
      in.read(reinterpret_cast<char *>(ref.data()), n);
      for (uint32_t c : {0u, 1u}) {
        if (kind == Layout::columns) {
          const auto width = stride / 2;
          queues[c]->copy(actual.data(), cards[c] + pos / 2, n / 2);
          queues[c]->synchronize();
          for (uint64_t i = 0; i < n; i += stride)
            compare(actual.data() + i / 2, ref.data() + i + c * width, width, name, c, (pos + i) / 2);
        } else {
          const auto start = kind == Layout::rows ? c * (bytes / 2) : 0;
          const auto end = kind == Layout::rows ? start + bytes / 2 : bytes;
          const auto first = std::max(start, pos), last = std::min(end, pos + n);
          if (first >= last) continue;
          queues[c]->copy(actual.data(), cards[c] + (first - start), last - first);
          queues[c]->synchronize();
          compare(actual.data(), ref.data() + (first - pos), last - first, name, c, first - start);
        }
      }
      pos += n;
    }
  }
  return total;
}

void check_draft(ze::Runtime &rt, const Weights &w, const Manifest &m, const char *path, uint64_t draft) {
  Residency load(rt, w, m.plan, m.split);
  require(load.draft_experts.size() == ids && load.experts.size() == layers * ids, "incomplete banks");
  ze::List q0(rt, 0, ze::List::immediate, true), q1(rt, 1, ze::List::immediate, true);
  std::ifstream in(path, std::ios::binary);
  const auto trunk = check_trunk(w, load, {&q0, &q1}, in, true);
  // Residency loads the checkpoint. Serving also packs each card's half of the BF16 output matrix.
  const auto head = w.tensors.at("output.weight").data.bytes / 2 / sizeof(uint16_t) / 32 * 17;
  require(trunk + ids * half + head == draft, "draft allocation mismatch");
  std::array<std::vector<uint8_t>, 2> actual;
  for (auto &buf : actual) buf.resize(half);
  std::vector<uint8_t> ref(2 * half);
  for (size_t i = 0; i < ids; ++i) {
    const auto &e = load.draft_experts[i];
    require(e.id == i && e.slot == i && e.tier == Tier::gpu && e.data && e.data1, "bad draft slot");
    q0.copy(actual[0].data(), e.data, half);
    q1.copy(actual[1].data(), e.data1, half);
    in.read(reinterpret_cast<char *>(ref.data()), ref.size());
    q0.synchronize();
    q1.synchronize();
    // Reassemble W1 by rows, W2 by columns, independently for codes and scales.
    uint64_t pos = 0;
    for (auto rows : {1u, 768u}) {
      for (auto bytes : {codes, scales}) {
        const auto width = bytes / rows / 2;
        for (uint32_t c : {0u, 1u})
          for (uint32_t r = 0; r < rows; ++r)
            compare(actual[c].data() + pos + r * width, ref.data() + 2 * pos + (2 * r + c) * width,
                    width, "draft expert " + std::to_string(i), c, pos + r * width);
        pos += bytes / 2;
      }
    }
    require(pos == half, "short draft expert");
  }
  require(in.peek() == std::char_traits<char>::eof(), "trailing draft reference bytes");
  uint64_t gpu = 0, host = 0, disk = 0;
  for (const auto &e : load.experts) {
    if (e.tier == Tier::gpu) gpu += half;
    else (e.tier == Tier::host ? host : disk) += 2 * half;
  }
  require(gpu == m.gpu && host == m.host && disk == m.disk, "target placement mismatch");
  for (uint32_t c : {0u, 1u})
    require(rt.device_bytes(c) + head == m.trunk + m.gpu + draft, "planner mismatch on GPU " + std::to_string(c));
  std::cout << "PASS: draft trunk/card=" << trunk << " packed/card=" << ids * half << " experts=" << ids
            << " device0_B=" << rt.device_bytes(0) << " device1_B=" << rt.device_bytes(1) << std::endl;
}

void check_experts(const Weights &w, Residency &load, Queues queues, const Manifest &m, Coverage &seen) {
  require(load.experts.size() == seen.size(), "wrong expert count");
  std::array<AlignedBuffer, 4> scratch;
  for (auto &buf : scratch) buf = aligned_buffer(codes + DirectReader::kAlign);
  std::array<std::vector<uint8_t>, 2> actual;
  for (auto &buf : actual) buf.resize(half);
  uint64_t gpu = 0, host = 0, disk = 0;
  for (size_t row = 0; row < layers; ++row) {
    const auto &p = m.plan[row];
    for (uint32_t slot = 0; slot < ids; ++slot) {
      const auto id = p.order.at(slot);
      const auto index = row * ids + id;
      const auto &e = load.experts.at(index);
      const auto tier = slot < p.gpu ? Tier::gpu : slot < p.gpu + p.host ? Tier::host : Tier::disk;
      const auto base = "layers." + std::to_string(p.layer) + ".experts." + std::to_string(id);
      require(e.layer == p.layer && e.id == id && e.tier == tier && bool(e.data) == (tier != Tier::disk) &&
                  bool(e.data1) == (tier == Tier::gpu) && e.slot == (tier == Tier::gpu ? slot : UINT32_MAX),
              "placement mismatch: " + base);
      const auto &w1 = w.tensors.at(base + ".w1.weight"), &w2 = w.tensors.at(base + ".w2.weight");
      const std::array src{w1.data, w1.scale.value(), w2.data, w2.scale.value()};
      std::array<const uint8_t *, 4> ref;
      load.reader().pool().run(4, [&](size_t i) {
        const auto &s = src[i], &span = e.spans[i];
        require(s.bytes == (i % 2 ? scales : codes) && span.shard == s.shard && span.offset == s.offset &&
                    span.bytes == s.bytes, "bad expert span: " + base);
        ref[i] = load.reader().read_one(s.shard, s.offset, s.bytes, scratch[i].get());
      });
      if (tier == Tier::gpu) {
        queues[0]->copy(actual[0].data(), e.data, half);
        queues[1]->copy(actual[1].data(), e.data1, half);
        for (uint32_t c : {0u, 1u}) {
          queues[c]->synchronize();
          uint64_t pos = 0;
          for (size_t i = 0; i < 4; ++i) {
            const auto rows = i < 2 ? 1u : 768u;
            const auto width = src[i].bytes / (2 * rows);
            for (uint32_t r = 0; r < rows; ++r) {
              compare(actual[c].data() + pos, ref[i] + (2 * r + c) * width, width, base, c, pos);
              pos += width;
            }
          }
          require(pos == half, "incomplete GPU expert");
        }
        gpu += half;
        seen.set(index);
      } else {
        DiskBacking::Lease lease;
        if (tier == Tier::disk) lease = load.backing().acquire(e.spans);
        uint64_t pos = 0;
        for (size_t i = 0; i < 4; ++i) {
          const auto plane = tier == Tier::disk ? lease.part(i) : std::span<const uint8_t>(e.data + pos, src[i].bytes);
          require(plane.size() == src[i].bytes && !std::memcmp(plane.data(), ref[i], plane.size()),
                  "CPU plane mismatch: " + base + " part=" + std::to_string(i));
          pos += plane.size();
        }
        (tier == Tier::host ? host : disk) += pos;
      }
    }
  }
  uint64_t used = 0;
  for (const auto &piece : load.arena().pieces()) used += piece.used;
  require(gpu == m.gpu && used == host && host == m.host && disk == m.disk, "expert totals mismatch");
  std::cout << "gpu_per_card_B=" << gpu << " host_B=" << host << " disk_B=" << disk
            << " gpu_ids_checked=" << seen.count() << '/' << seen.size() << std::endl;
}

void verify(ze::Runtime &rt, const Weights &w, const Manifest &m, const char *path, Coverage &seen) {
  uint64_t allocated = 0;
  for (const auto &s : m.split) {
    if (s.name.find(".experts.") != std::string::npos) continue;
    const auto &t = w.tensors.at(s.name);
    const auto kind = layout(s.name, t);
    const auto rows = kind == Layout::columns ? t.shape.front() : 1;
    const auto bytes = kind == Layout::replica ? t.data.bytes : t.data.bytes / 2;
    const auto stride = kind == Layout::columns ? t.data.bytes / rows : bytes;
    require(s.rows == rows && s.row_bytes == bytes / rows && s.stride == stride, "wrong split: " + s.name);
    allocated += (bytes + 255) / 256 * 256;
  }
  Residency load(rt, w, m.plan, m.split);
  const auto backing = load.arena().backing();
  require(backing.known && backing.hugetlb_1g == load.arena().pieces().size() * (1ull << 30) &&
              !backing.hugetlb_2m && !backing.thp && !backing.ordinary, "arena not fully backed by 1 GiB HugeTLB");
  for (uint32_t c : {0u, 1u})
    require(rt.device_bytes(c) == allocated + m.gpu, "allocation mismatch on GPU " + std::to_string(c));
  ze::List q0(rt, 0, ze::List::immediate, true), q1(rt, 1, ze::List::immediate, true);
  std::ifstream in(path, std::ios::binary);
  const auto trunk = check_trunk(w, load, {&q0, &q1}, in, false);
  require(in.peek() == std::char_traits<char>::eof(), "trailing reference bytes");
  require(trunk == m.trunk, "trunk total mismatch");
  std::cout << "trunk_per_card_B=" << trunk << " device0_B=" << rt.device_bytes(0)
            << " device1_B=" << rt.device_bytes(1) << std::endl;
  check_experts(w, load, {&q0, &q1}, m, seen);
}
}  // namespace

int main(int argc, char **argv) try {
  require(argc >= 3, "nemochonk_split MODEL_DIR MANIFEST [--reference FILE | FILE [COVERAGE_MANIFEST ...]]");
  auto m = read_manifest(argv[2]);
  const bool draft = argc == 6 && std::string(argv[3]) == "--draft";
  const auto w = load_weights(argv[1], draft);
  ze::Runtime rt;
  if (argc >= 4 && std::string(argv[3]) == "--reference") {
    require(argc == 5, "expected capture path");
    capture(rt, w, m.plan, argv[4]);
    return 0;
  }
  require(rt.ncards() == 2 && rt.cards()[0].pci != rt.cards()[1].pci, "expected two distinct GPUs");
  if (draft) {
    check_draft(rt, w, m, argv[4], std::stoull(argv[5]));
    return 0;
  }
  Coverage seen;
  const std::string path = argc >= 4 ? argv[3] : std::string(argv[2]) + ".reference";
  verify(rt, w, m, path.c_str(), seen);
  for (int i = 4; i < argc; ++i) {
    auto next = read_manifest(argv[i]);
    for (size_t row = 0; row < layers; ++row)
      require(next.plan[row].layer == m.plan[row].layer, "coverage layer mismatch");
    verify(rt, w, next, path.c_str(), seen);
  }
  require(seen.all(), "incomplete GPU expert coverage");
  std::cout << "PASS: byte identity on both cards\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "split check failed: " << e.what() << '\n';
  return 1;
}
