// One decode row on two cards. Only the exchange and its dependencies are real;
// synthetic producers and consumers replace the model's arithmetic.
#include "ze/library.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace ze = engine::ze;
using Word = uint32_t;
constexpr Word sender = 1u << 14, step = 1u << 15;
constexpr unsigned warm = 20, samples = 120;
static_assert(6 * (warm + samples) < 1024);
static_assert(12 * (warm + samples) < 65536);
constexpr unsigned stride = 42 * 1024 / sizeof(Word);
static_assert(stride < sender);

std::vector<unsigned> schedule(bool sparse) {
  // KiB per sender, in engine/models/nemochonk/tensors.py LAYER_PATTERN order.
  constexpr std::string_view tags = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
  std::vector<unsigned> sizes{3};
  for (char tag : tags) {
    if (sparse && tag == '*') sizes.push_back(16);
    sizes.push_back(tag == 'E' ? 42 : 12);
  }
  if (sizes.size() != (sparse ? 81 : 73)) throw std::logic_error("wrong round count");
  for (auto &n : sizes) n *= 1024 / sizeof(Word);
  return sizes;
}

enum Path { local, host, peer };

struct Buffers {
  Word *seed, *slots, *seen, *readback;
};

void run(ze::Runtime &rt, ze::Library &lib, const std::vector<unsigned> &sizes, Path path, unsigned &sequence) {
  const char *name = path == local ? "local" : path == host ? "host" : "peer";
  const unsigned rounds = sizes.size();
  const Word trial = 1u << (rounds == 1 ? 16 : 22);
  size_t bytes = 0;
  for (auto n : sizes) bytes += n * sizeof(Word);
  std::printf("config path=%s rounds=%u bytes_per_sender=%zu warm=%u samples=%u\n", name, rounds, bytes, warm, samples);
  std::array<Buffers, 2> b{};
  for (unsigned c : {0u, 1u}) {
    const size_t slot_bytes = 4 * stride * sizeof(Word);
    b[c].seed = static_cast<Word *>(rt.alloc_host(sizeof(Word)));
    b[c].slots = static_cast<Word *>(path == host ? rt.alloc_host(slot_bytes) : rt.alloc_device(c, slot_bytes));
    b[c].seen = static_cast<Word *>(rt.alloc_device(c, 2 * bytes));
    b[c].readback = static_cast<Word *>(rt.alloc_host(2 * bytes));
  }
  auto events = path == local ? nullptr : std::make_unique<ze::EventPool>(rt, 2 * rounds);
  std::array<std::unique_ptr<ze::List>, 2> lists, reads;
  for (unsigned c : {0u, 1u}) {
    lists[c] = std::make_unique<ze::List>(rt, c, ze::List::regular, false, false);
    auto &list = *lists[c];
    const auto produce = lib.get(c, "nemochonk_exchange", "produce");
    const auto consume = lib.get(c, "nemochonk_exchange", "consume");
    Word *previous = b[c].seed, *seen = b[c].seen;
    for (unsigned r = 0; r < rounds; ++r) {
      // The opposite signal at r+1 follows consumption at r, so r+2 can reuse this slot.
      auto block = [&](unsigned card, unsigned source) {
        return b[card].slots + (2 * (r % 2) + source) * stride;
      };
      Word *own = block(c, c);
      Word *incoming = path == host ? block(1 - c, 1 - c) : path == peer ? block(c, 1 - c) : own;
      const Word flip = r && path != local ? sender : 0;
      const unsigned groups = sizes[r] / 64;
      const auto signal = events ? (*events)[2 * r + c] : nullptr;
      list.launch(produce, {previous, flip, own}, groups, 1, 1, 64, 1, 1, path == host ? signal : nullptr);
      if (path == peer) list.copy(block(1 - c, c), own, sizes[r] * sizeof(Word), signal);
      if (events) list.wait({(*events)[2 * r + 1 - c]});
      list.launch(consume, {own, incoming, seen}, groups, 1, 1, 64);
      previous = seen + 1;
      seen += 2 * sizes[r];
    }
    list.close();
    reads[c] = std::make_unique<ze::List>(rt, c, ze::List::regular);
    reads[c]->copy(b[c].readback, b[c].seen, 2 * bytes);
    reads[c]->close();
  }

  using Clock = std::chrono::steady_clock;
  std::array<double, samples> times{};
  for (unsigned t = 0; t < warm + samples; ++t) {
    // Unique (trial, round, sender, word) within this invocation.
    const Word base = ++sequence * trial;
    for (unsigned c : {0u, 1u}) *b[c].seed = base + c * sender;
    const auto start = Clock::now();
    if (events)
      for (unsigned i = 0; i < events->size(); ++i) ZE_CHECK(zeEventHostReset((*events)[i]));
    for (auto &list : lists) list->execute();
    for (auto &list : lists) list->synchronize();
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();

    for (auto &read : reads) read->execute();
    for (auto &read : reads) read->synchronize();
    for (unsigned c : {0u, 1u}) {
      const Word *p = b[c].readback;
      for (unsigned r = 0; r < rounds; ++r) {
        for (unsigned i = 0; i < sizes[r]; ++i) {
          for (unsigned lane : {0u, 1u}) {
            const unsigned src = lane && path != local ? 1 - c : c;
            const Word expected = base + (r + 1) * step + src * sender + i;
            const Word got = *p++;
            if (got != expected) {
              std::fprintf(stderr, "path=%s rounds=%u trial=%u card=%u round=%u word=%u lane=%u got=%08x want=%08x\n",
                           name, rounds, t, c, r, i, lane, got, expected);
              throw std::runtime_error("exchange mismatch");
            }
          }
        }
      }
    }
    if (t >= warm) {
      times[t - warm] = us;
      std::printf("sample path=%s rounds=%u index=%u chain_us=%.3f round_us=%.6f\n", name, rounds, t - warm, us,
                  us / rounds);
    }
  }
  std::sort(times.begin(), times.end());
  const double median = (times[samples / 2 - 1] + times[samples / 2]) / 2;
  const double p95 = times[(95 * samples + 99) / 100 - 1];
  std::printf("verified path=%s rounds=%u median_chain_us=%.3f p95_chain_us=%.3f median_round_us=%.6f p95_round_us=%.6f\n",
              name, rounds, median, p95, median / rounds, p95 / rounds);
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char **argv) try {
  const bool single = argc == 2 && std::string_view(argv[1]) == "--single";
  if (argc != 1 && !single) throw std::invalid_argument("usage: nemochonk_exchange [--single]");
  ze::Runtime rt(2);
  ze::Library lib(rt);
  for (unsigned c : {0u, 1u}) {
    const auto &card = rt.cards()[c];
    ze_bool_t access = false;
    ZE_CHECK(zeDeviceCanAccessPeer(card.device, rt.cards()[1 - c].device, &access));
    std::printf("card=%u pci=%s name=%s peer=%u\n", c, card.pci.c_str(), card.name.c_str(), unsigned(access));
    if (!access) throw std::runtime_error("peer access unavailable");
  }
  unsigned sequence = 0;
  auto measure = [&](const std::vector<unsigned> &sizes) {
    for (auto path : {local, host, peer}) run(rt, lib, sizes, path, sequence);
  };
  if (single) {
    // Charge a full pair of submissions and completion waits to every round.
    for (unsigned kib : {3u, 12u, 42u, 16u}) measure({kib * 1024u / unsigned(sizeof(Word))});
  } else {
    for (bool sparse : {false, true}) measure(schedule(sparse));
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
