// Whole and split CPU products with one or two disk slots. No checkpoint or device.
#include <unistd.h>

#include <algorithm>
#include <array>
#include <vector>

#include "cpu/features.h"
#include "models/nemochonk/experts.h"
#include "models/nemochonk/misses.h"
#include "models/nemochonk/router.h"
#include "test_util.h"

namespace {
using namespace engine;
using namespace engine::nemochonk;

constexpr size_t width = Router::latent, hidden = Experts::hidden, bytes = Experts::slot_bytes;
constexpr size_t codes = width * hidden / 2, scales = width * hidden / 32, matrix = codes + scales;

// W1 is all ones. The two halves of W2 contain 1 and 1/4 with alternating row signs.
std::vector<uint8_t> packed(size_t parts, uint32_t cut = 0) {
  ExpertPartition layout(parts == 2, cut);
  std::vector<uint8_t> slot(bytes);
  for (size_t p = 0; p < parts; ++p) {
    const auto local = layout.width(p);
    auto *w1 = slot.data() + layout.offset(p);
    auto *w2 = w1 + layout.bytes(p) / 2;
    std::fill_n(w1, layout.part(codes, p), 0x22);
    std::fill_n(w1 + layout.part(codes, p), layout.part(scales, p), 127);
    for (size_t row = 0; row < width; ++row)
      for (size_t col = 0; col < local; col += 32) {
        const bool right = layout.start(hidden, p) + col >= hidden / 2;
        const auto i = row * (local) + col;
        std::fill_n(w2 + i / 2, 16, (right ? 0x11 : 0x22) | (row % 2 ? 0x88 : 0));
        w2[layout.part(codes, p) + i / 32] = right ? 126 : 127;
      }
  }
  return slot;
}

void check(CpuExperts &cpu, DiskBacking &disk, bool split, uint32_t cut = 0) {
  auto data = packed(split ? 2 : 1, cut);
  const std::array<DiskSpan, 4> planes{{{0, 0, codes}, {0, codes, scales}, {0, matrix, codes},
                                        {0, matrix + codes, scales}}};
  const ResidentExpert layer[] = {{5, 0, Tier::host, data.data(), {}}, {5, 1, Tier::disk, nullptr, planes},
                                  {5, 2, Tier::disk, nullptr, {{{0, 0, matrix}, {0, matrix, matrix}}}}};
  const MissJob jobs[] = {{0, 0, 0}, {1, 0, 4}, {0, 1, 1}, {0, 1, 2}, {1, 2, 9}};
  std::vector<uint16_t> x(2 * width, 0x3f80);
  std::fill_n(x.data() + width, width, 0xbf80);
  std::vector<float> output(2 * Router::used * width, -7.f), expected = output;
  // Positive input reaches the cap, negative input gives zero. Misses have no gate weight.
  for (const auto &job : jobs)
    for (size_t i = 0; i < width; ++i) {
      const float v = job.row ? 0.f : 256.f * (hidden / 2) * 1.25f;
      expected[(job.row * Router::used + job.rank) * width + i] = i % 2 ? -v : v;
    }
  Misses service(cpu, disk, split, cut);
  service.submit(layer, {}, 2);
  const auto hits = service.execute(nullptr, nullptr).get();
  EXPECT(hits.disk.empty() && hits.cpu.empty(), "empty batch started work");
  service.submit(layer, jobs, 2);
  service.cancel();
  auto bad = std::to_array(layer);
  bad[2].spans[1].offset = bytes;
  service.submit(bad, jobs, 2);
  try {
    service.execute(x.data(), output.data()).get();
    EXPECT(false, "failed read accepted");
  } catch (const std::runtime_error &) {
  }
  std::fill(output.begin(), output.end(), -7.f);
  service.submit(layer, jobs, 2);
  const auto stats = split ? service.execute(x.data(), output.data()).get() : service.compute(x.data(), output.data());
  EXPECT(stats.disk_experts == 2 && stats.host_experts == 1 && stats.disk_bytes == 2 * bytes,
         "miss grouping or read amplification");
  const size_t batches = disk.capacity() == 1 ? 2 : 1;
  EXPECT(stats.disk.size() == batches && stats.cpu.size() == batches + 1, "disk batches and one host batch");
  for (size_t i = 0; i < output.size(); ++i)
    EXPECT(output[i] == expected[i], "split=%d output[%zu] = %g, want %g", split, i, output[i], expected[i]);
}
}  // namespace

int main() {
  if (const auto missing = missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty()) return test::skip(missing);
  char path[] = "nano-misses.XXXXXX";
  const int fd = mkstemp(path);
  const auto data = packed(1);
  EXPECT(fd >= 0 && write(fd, data.data(), bytes) == ssize_t(bytes), "create expert shard");
  close(fd);
  try {
    DirectReader reader({path}, 1);
    unlink(path);
    Pool pool(2);
    CpuExperts cpu(pool);
    for (size_t slots : {1, 2}) {
      DiskBacking disk(reader, slots, bytes);
      for (bool split : {false, true}) check(cpu, disk, split);
      for (uint32_t cut : {768, 1664, 2432, 3328}) check(cpu, disk, true, cut);
    }
  } catch (const std::runtime_error &e) {
    unlink(path);
    if (std::string(e.what()).find("with O_DIRECT") != std::string::npos) return test::skip(e.what());
    throw;
  }
}
