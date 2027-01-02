#include "runs.h"

#include <array>
#include <cstring>
#include <span>
#include <stdexcept>

#include "quant.h"

namespace engine {

namespace {
struct Field {
  uint32_t offset, bytes;
  uint64_t run;
};

// One run per field. Quant types differ in file order as well as in field sizes.
struct Layout {
  std::array<Field, quant_nfields(QT_IQ2_S)> data;
  uint32_t count;
  std::span<const Field> fields() const { return {data.data(), count}; }

  Layout(uint32_t type, uint64_t blocks) {
    count = quant_nfields(type);
    if (count > data.size()) throw std::invalid_argument("too many quant fields");
    uint64_t start = 0;
    for (uint32_t f = 0; f < count; ++f) {
      const uint32_t size = quant_field_size(type, f);
      data[f] = {quant_field_offset(type, f), size, start};
      start += blocks * size;
    }
  }
};
}  // namespace

uint64_t runs_bytes(uint32_t type, uint64_t nblocks) { return nblocks * quant_block_bytes(type); }

void to_runs(uint32_t type, const std::vector<SliceSpec> &specs, uint8_t *dst) {
  uint32_t bb = quant_block_bytes(type);
  if (bb == 0) throw std::runtime_error("to_runs: unknown type");
  uint64_t n = 0;
  for (auto &s : specs) n += s.rows * s.nblk;
  const Layout layout(type, n);
  uint64_t k = 0;
  for (auto &s : specs) {
    for (uint64_t r = 0; r < s.rows; r++) {
      const uint8_t *row = s.base + (s.row0 + r) * s.row_bytes + s.blk0 * bb;
      for (uint64_t j = 0; j < s.nblk; j++, k++) {
        const uint8_t *blk = row + j * bb;
        for (auto f : layout.fields())
          std::memcpy(dst + f.run + k * f.bytes, blk + f.offset, f.bytes);
      }
    }
  }
}

void from_runs(uint32_t type, const uint8_t *src, uint64_t n, uint8_t *dst) {
  uint32_t bb = quant_block_bytes(type);
  const Layout layout(type, n);
  for (uint64_t k = 0; k < n; k++)
    for (auto f : layout.fields())
      std::memcpy(dst + k * bb + f.offset, src + f.run + k * f.bytes, f.bytes);
}

}  // namespace engine
