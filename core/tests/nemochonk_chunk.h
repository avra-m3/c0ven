// One head, with repeated orthogonal keys. Three updates per token split across two full chunks and a tail.
#pragma once

#include <cmath>
#include <vector>

#include "nemochonk_reference.h"

namespace nano_ref {

struct Chunk {
  static constexpr unsigned rows = 45, steps = rows * Gdp::updates, k = Gdp::key, v = Gdp::value;
  static constexpr unsigned width = 2 * k + v, chunks = (steps + 63) / 64;
  static unsigned key(unsigned i) { return (i % 23) * 37 % k; }
  static unsigned query(unsigned i) { return key(i + 19); }
  static double decay(unsigned i) { return i % 33 ? 1 : .5; }
  static double value(unsigned i, unsigned c) { return int((i * 7 + c) % 3) - 1; }
  std::vector<double> state, raw;

  Chunk() : state(k * v), raw(rows * v) {
    for (unsigned i = 0; i < steps; ++i)
      for (unsigned c = 0; c < v; ++c) {
        auto *s = state.data() + c * k;
        for (unsigned d = 0; d < k; ++d) s[d] *= decay(i);
        s[key(i)] += .5 * (value(i, c) - s[key(i)]);
        if (i % 3 == 2) raw[i / 3 * v + c] = s[query(i)] / std::sqrt(double(k));
      }
  }
};
}  // namespace nano_ref
