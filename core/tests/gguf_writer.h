// Serialize fields and length-prefixed strings for small GGUF fixtures.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace test {

struct GgufWriter {
  std::vector<uint8_t> b;
  template <class T>
  void put(T v) {
    const auto *p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof v);
  }
  void str(const std::string &s) {
    put<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
};

}  // namespace test
