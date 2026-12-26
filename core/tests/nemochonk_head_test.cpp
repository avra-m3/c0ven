// Exercise the buffers and input addresses passed to mv_xmx_bf16 without a device.
#include "models/nemochonk/head.h"
#include "test_util.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr size_t E = 3072;

void check_prompt() {
  using engine::StepInput;
  for (auto mode : {StepInput::prompt_prefix, StepInput::prompt_last}) {
    std::vector<std::vector<int>> rows;
    unsigned projections = 0, flushes = 0;
    auto project = [&](uint32_t row) {
      ++projections;
      rows.push_back({int(row)});
    };
    engine::nemochonk::prompt_head(mode, 8, rows, project, [&] { ++flushes; });
    const unsigned scores = mode == StepInput::prompt_last;
    EXPECT(projections == scores && flushes == 1 - scores, "expected %u projections, got %u", scores, projections);
    EXPECT(rows.size() == 8, "missing prompt rows");
    for (unsigned i = 0; i < rows.size() - scores; ++i) EXPECT(rows[i].empty(), "scored row %u", i);
    if (scores) EXPECT(rows.back() == std::vector<int>{7}, "wrong last row");
    engine::nemochonk::prompt_head(StepInput::prompt_last, 4, rows, project, [&] { ++flushes; }, true);
    EXPECT(rows.size() == 9 && rows.back() == std::vector<int>{3}, "prompt_runs returns one row per run");
  }
}

struct HostList {
  void copy(void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); }
};

bool check(uint32_t capacity) {
  engine::nemochonk::HeadBuffers<E> buffers;
  std::vector<uint16_t> storage[2];
  unsigned next = 0;
  buffers.allocate(capacity, [&](size_t words) {
    auto &v = storage[next++];
    v.resize(words);
    return v.data();
  });
  for (size_t i = 0; i < buffers.rows * E; ++i) buffers.norm[i] = uint16_t(i + i / E);
  HostList list;
  bool ok = true;
  auto run = [&](uint32_t row, uint32_t live, bool normalized) {
    const auto *x = buffers.input(list, row, live, normalized);
    const auto address = reinterpret_cast<uintptr_t>(x);
    for (const auto &v : storage) {
      const auto base = reinterpret_cast<uintptr_t>(v.data());
      if (address < base || address >= base + v.size() * 2) continue;
      const size_t available = base + v.size() * 2 - address;
      if (available < 8 * E * 2) {
        std::printf("capacity=%u length=%u overread=%zu B\n", capacity, row + live, 8 * E * 2 - available);
        return false;
      }
      const size_t first = normalized ? row : 0;
      for (size_t i = 0; i < live * E; ++i)
        if (x[i] != uint16_t(first * E + i + first + i / E)) return false;
      return true;
    }
    return false;
  };
  for (uint32_t n = 1; n <= capacity; ++n) {
    ok &= run(n - 1, 1, true);
    ok &= run(n - 1, 1, false);
  }
  for (uint32_t n = 1; n <= 8; ++n) {
    ok &= run(0, n, true);
    ok &= run(0, n, false);
  }
  std::printf("capacity=%u prompt=1..%u decode=1..8 %s\n", capacity, capacity, ok ? "PASS" : "FAIL");
  return ok;
}
}  // namespace

int main() {
  check_prompt();
  bool ok = true;
  for (uint32_t capacity : {1u, 8u, 9u, 31u, 2367u, 2368u, 2369u}) ok &= check(capacity);
  return ok ? 0 : 1;
}
