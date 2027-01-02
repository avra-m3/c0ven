// Byte-exact field, axis and page remaps without a driver or model.
#include "models/nemochonk/migration.h"
#include "models/shared/reshard.h"
#include "models/shared/qwen-family/expert_reshard.h"

#include <array>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "quant.h"
#include "test_util.h"

using namespace engine;
using namespace engine::shared;

namespace {
using Buffer = std::vector<uint8_t>;

void round_trip(uint32_t type, bool columns, uint32_t repeats, uint32_t cut) {
  const uint32_t block = quant_block_values(type);
  const uint32_t rows = columns ? 17 : 10 * repeats;
  const uint32_t cols = (columns ? 10 * repeats : 7) * block;
  const auto layout = type == QT_BF16 ? WeightLayout::row_major : WeightLayout::quant_runs;
  const auto bytes = packed_weight_bytes(layout, type, rows, cols);
  Buffer raw(bytes), packed(bytes), back(bytes), first(bytes * cut / 10), second(bytes - first.size());
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 113 + i / 47) % 251);
  pack_weight(layout, type, {{raw.data(), bytes / rows, 0, rows, 0, cols / block}}, rows, cols, packed.data());
  auto shard = [&](Buffer &b, uint32_t n) -> MatrixShard {
    return {{nullptr, b.data()}, columns ? rows : rows / 10 * n, columns ? cols / 10 * n : cols, layout};
  };
  const auto whole = shard(packed, 10);
  const MatrixShard pair[] = {shard(first, cut), shard(second, 10 - cut)};
  Transfer t;
  t.matrix(type, pair[0], {&whole, 1}, 0, columns, repeats);
  t.matrix(type, pair[1], {&whole, 1}, columns ? cut * block : cut, columns, repeats);
  // Check one shard independently so symmetric errors cannot cancel on the way back.
  Buffer local(first.size());
  unpack_weight(layout, type, first.data(), pair[0].rows, pair[0].cols, local.data());
  const size_t pitch = columns ? rows * repeats : repeats;
  for (size_t i = 0; i < pitch; ++i)
    EXPECT(!std::memcmp(local.data() + i * local.size() / pitch, raw.data() + i * bytes / pitch,
                        local.size() / pitch), "type %u: wrong stripe %zu", type, i);
  Buffer a(bytes / 2), b(bytes / 2);
  const MatrixShard halves[] = {shard(a, 5), shard(b, 5)};
  t.matrix(type, halves[0], pair, 0, columns, repeats);
  t.matrix(type, halves[1], pair, columns ? 5 * block : 5, columns, repeats);
  t.matrix(type, shard(back, 10), halves, 0, columns, repeats);
  EXPECT(back == packed, "type %u: reversible packed transform", type);
  unpack_weight(layout, type, back.data(), rows, cols, packed.data());
  EXPECT(raw == packed, "type %u: source bytes lost", type);
}
void expert_trip(uint32_t ga, uint32_t dn, uint32_t F, uint32_t cut) {
  using namespace engine::qwen_family;
  constexpr uint32_t E = 512;
  const ExpertBank bank{0, 0, 1, 1, E, F, E};
  auto bytes = [F](uint32_t t) { return uint64_t(E) * F / quant_block_values(t) * quant_block_bytes(t); };
  const GgufTensor g{"gate", ga, {E, F, 1}, 0, 0, bytes(ga)}, d{"down", dn, {F, E, 1}, 0, 0, bytes(dn)};
  HostLayer full(bank, g, g, d), pair(bank, g, g, d), reverse(bank, g, g, d);
  full.cache_layout(1);
  pair.cache_layout(2, cut);
  reverse.cache_layout(2, F - cut);
  Buffer raw(2 * bytes(ga) + bytes(dn)), split(raw.size()), back(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 59 + i / 137) % 251);
  Transfer t;
  auto dest = [](HostLayer &h, std::array<Buffer, 2> &buf) {
    std::vector<Region> out;
    for (uint32_t r = 0; r < h.down_parts; ++r) {
      buf[r].resize(h.slices[r].layout.slot_bytes);
      out.emplace_back(nullptr, buf[r].data());
    }
    return out;
  };
  std::array<Buffer, 2> a, b, c;
  auto one = dest(full, a), left = dest(pair, b), right = dest(reverse, c);
  reshard_expert(t, {full, {}, full.view(raw.data())}, pair, left, nullptr);
  reshard_expert(t, {pair, left, {}}, reverse, right, nullptr);
  // Check every packed down row before rejoining: opposite offset mistakes in
  // the two directions could otherwise pass a round trip.
  const auto pitch = bytes(dn) / E;
  for (uint32_t r = 0; r < 2; ++r) {
    const auto first = r ? F - cut : 0, width = r ? cut : F - cut;
    const auto row = pitch * width / F;
    Buffer local(row * E);
    unpack_weight(WeightLayout::quant_runs, dn, c[r].data() + reverse.slices[r].layout.down_off, E, width, local.data());
    for (uint32_t i = 0; i < E; ++i)
      EXPECT(!std::memcmp(local.data() + i * row, raw.data() + 2 * bytes(ga) + i * pitch + first * pitch / F, row),
             "wrong down slice for type %u, rank %u, row %u", dn, r, i);
  }
  reshard_expert(t, {reverse, right, {}}, full, one, nullptr);
  reshard_expert(t, {full, one, {}}, pair, {}, split.data());
  reshard_expert(t, {pair, {}, pair.view(split.data())}, full, {}, back.data());
  EXPECT(raw == back, "reconstructed resident and host bytes %u %u", ga, dn);
  reshard_expert(t, {pair, {}, pair.view(split.data())}, reverse, right, nullptr);
  reshard_expert(t, {reverse, right, {}}, full, {}, back.data());
  EXPECT(raw == back, "unequal host down columns %u %u", ga, dn);
}
void spill_recovery() {
  const uint8_t reserved[] = {1, 0, 1, 0};
  const auto grow = recycle(reserved, 6, 3);
  EXPECT(grow.extra_huge == 1 &&
             (grow.pieces == std::vector<uint32_t>{0, Recycle::fresh, 1, 2, Recycle::fresh, 3}),
         "growth lost a piece or the huge-page cap");
  const auto shrink = recycle(reserved, 2, 2);
  EXPECT((shrink.pieces == std::vector<uint32_t>{0, 2}) && !shrink.extra_huge, "shrink released a reserved piece");
  // Six experts share one mapping. Change both their offsets and their owners,
  // failing before and after each bank publishes its inverse.
  constexpr size_t bytes = 97;
  for (const auto shift : {0u, 13u}) {
    for (uint32_t stop = 0; stop <= 9; ++stop) {
      Buffer arena(7 * bytes);
      std::iota(arena.begin(), arena.end(), uint8_t(0));
      const auto before = arena;
      Drain d(Transfer::staging + 10 * bytes);
      auto old = [&](uint32_t i) { return arena.data() + i * bytes; };
      auto next = [&](uint32_t i) { return old((i + 3) % 6) + shift; };
      auto transform = [](const uint8_t *in, uint8_t *out) {
        for (size_t j = 0; j < bytes; ++j) out[j] = in[j] ^ 0xba;
      };
      for (uint32_t i = 0; i < 6; ++i) d.remember(i / 2, old(i), bytes);
      uint32_t step = 0;
      for (uint32_t bank = 0; bank < 3 && step < stop; ++bank) {
        for (uint32_t i : {2 * bank, 2 * bank + 1}) {
          if (step == stop) break;
          d.protect(bank, next(i), bytes);
          transform(d.read(old(i)), next(i));
          for (size_t j = 0; j < bytes; ++j)
            EXPECT(next(i)[j] == (before[i * bytes + j] ^ 0xba), "forward alias at %u", i);
          ++step;
        }
        if (step == stop) break;
        if (!bank) d.preserve(old(1));  // no inverse for the slot that went to disk
        d.moved(bank, [&, bank] {
          for (uint32_t i : {2 * bank, 2 * bank + 1})
            if (auto *out = d.recover(old(i))) {
              EXPECT(i != 1, "asked to read a demoted slot");
              transform(next(i), out);
            }
        }, [] {});
        ++step;
      }
      d.reverse();
      d.restore();
      EXPECT(!std::memcmp(arena.data(), before.data(), 6 * bytes), "spill rollback failed at %u", stop);
    }
  }
  Buffer slot(bytes, 42);
  Drain shortfall(Transfer::staging + bytes - 1);
  shortfall.remember(0, slot.data(), bytes);
  try {
    shortfall.protect(0, slot.data(), bytes);
    EXPECT(false, "admitted a spill with no recovery space");
  } catch (const std::invalid_argument &) {
    shortfall.reverse();
    shortfall.restore();
  }
  EXPECT(slot == Buffer(bytes, 42), "refusal corrupted a resident expert");
}

void nano_trip() {
  using namespace engine::nemochonk;
  const ExpertPartition full, left(true, 768), right(true, 3328);
  Buffer raw(Experts::slot_bytes), a(raw.size()), b(raw.size()), back(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 73 + i / 197) % 251);
  const Region one{nullptr, raw.data()}, last{nullptr, back.data()};
  const Region x[] = {{nullptr, a.data()}, {nullptr, a.data() + left.bytes(0)}};
  const Region y[] = {{nullptr, b.data()}, {nullptr, b.data() + right.bytes(0)}};
  Transfer t;
  move_mxfp4(t, full, {&one, 1}, left, x);
  // W1 rows are contiguous, W2 columns are strided. Check the two planes of each matrix.
  for (size_t rank = 0; rank < 2; ++rank) {
    size_t dst = 0, src = 0;
    for (size_t rows : {1, 768}) {
      for (size_t bytes : {16, 1}) {
        const auto stride = 768 * Experts::hidden / 32 * bytes / rows;
        const auto width = 768 * left.width(rank) / 32 * bytes / rows;
        for (size_t i = 0; i < rows; ++i) {
          const auto begin = src + i * stride + (rank ? stride - width : 0);
          EXPECT(!std::memcmp(x[rank].data + dst, raw.data() + begin, width), "wrong Nano plane at %zu", dst);
          dst += width;
        }
        src += stride * rows;
      }
    }
    EXPECT(dst == left.bytes(rank), "Nano plane coverage");
  }
  move_mxfp4(t, left, x, right, y);
  move_mxfp4(t, right, y, full, {&last, 1});
  EXPECT(raw == back, "reassembled MXFP4 bytes");
}
}  // namespace

int main() {
  {
    engine::ze::Retirement guard;
    EXPECT(!guard.confirmed(), "no context destroyed");
    engine::ze::Retirement::note(ZE_RESULT_SUCCESS, true);
    EXPECT(guard.confirmed(), "context released");
    engine::ze::Retirement::note(ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE);
    EXPECT(!guard.confirmed(), "unconfirmed cleanup");
  }
  spill_recovery();
  nano_trip();
  expert_trip(QT_IQ3_S, QT_IQ4_XS, 2048, 768);
  expert_trip(QT_Q8_0, QT_Q2_0, 2048, 768);
  expert_trip(QT_Q4_K, QT_Q6_K, 768, 512);    // three quantization blocks
  expert_trip(QT_IQ3_S, QT_IQ4_NL, 576, 256);  // nine prompt tiles
  for (uint32_t type : {QT_BF16, QT_Q2_0, QT_IQ3_S, QT_IQ4_XS, QT_Q8_0, QT_IQ4_NL})
    for (bool columns : {false, true})
      for (uint32_t n : {1, 3, 6})
        for (uint32_t cut : {2, 5, 7}) round_trip(type, columns, n, cut);
  const uint32_t map[] = {0, 2, 1, UINT32_MAX, 3, 4, 5};
  const auto runs = page_runs(map, 1, 2, 0, 0);
  EXPECT(runs.size() == 2 && !runs[0].from && !runs[0].to && runs[0].count == 2, "striped pages");
  EXPECT(runs[1].from == 5 && runs[1].to == 2 && runs[1].count == 1, "local page number");
  const auto other = page_runs(map, 2, 1, 0, 0);
  EXPECT(other.size() == 3 && other[0].count == 2 && other[2].from == 3, "merging index keys");
  uint8_t data[16]{};
  const Stripe one[] = {{{nullptr, data}, 8}};
  try {
    Transfer{}.stripes({nullptr, data + 8}, one, 7, 2, 1);
    EXPECT(false, "out-of-range stripe");
  } catch (const std::invalid_argument &) {
  }
}
