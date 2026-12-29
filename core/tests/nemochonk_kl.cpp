// Target-only Nano reference scores. tools/check_nano.py verifies the inputs and plans the placement.
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <stdexcept>

#include "kl_score.h"
#include "models/nemochonk/model.h"
#include "models/open.h"

namespace {

using namespace engine;
using namespace test::kl;

void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

Dump run(const std::string &path, const Options &opt, const std::vector<SetRow> &set, uint32_t first) {
  auto model = open_model(path, opt);
  const auto &info = model->info();
  require(info.cards == opt.max_cards && info.vocab == kNano.vocab && !model->drafter(), "wrong Nano target");
  require(!opt.hugetlb_arena || info.arena_huge_bytes >= info.arena_bytes, "incomplete arena backing");
  std::printf("loaded in %.1f s: %u card(s), %u experts per layer cached\n", info.seconds, info.cards,
              info.experts_per_layer);
  std::vector<uint32_t> pages(model->kv_pages());
  std::iota(pages.begin(), pages.end(), 0);
  model->kv_need(pages.size());
  Dump out(set.size());
  std::vector<int32_t> order(info.vocab);
  for (size_t s = 0; s < set.size(); ++s) {
    const auto &t = set[s].tokens;
    model->reset_slot(0);
    model->set_pages(0, 0, pages.data(), pages.size());
    for (uint32_t at = 0; at < first;) {
      const auto n = std::min(first - at, model->prompt_chunk());
      require(n, "prompt path unavailable");
      const auto row = row_at(0, at, t[at], t);
      Model::PromptRun prompt{0, at, t.data() + at, n, row.p1, row.p2, row.p3};
      model->prompt_runs(&prompt, 1);
      at += n;
    }
    out[s].first = first;
    for (uint32_t i = first; i + 1 < t.size(); ++i) {
      auto row = row_at(0, i, t[i], t);
      const auto cand = model->step(&row, 1);
      require(cand.size() == 1 && !cand[0].empty(), "missing candidate");
      const auto readback = nemochonk::decode_readback(*model);
      out[s].append(score_position(readback.logits, t[i + 1], order, cand[0][0].token, i));
    }
  }
  return out;
}

}  // namespace

int main(int argc, char **argv) try {
  const bool paired = argc == 6 && std::string_view(argv[1]) == "--ab";
  require(paired || argc == 9, "usage: nemochonk_kl_test SET BASE MODEL PLACEMENT CARDS ARENA_PIECES PREFIX DUMP\n"
                               "       nemochonk_kl_test --ab SET BASE BEFORE AFTER");
  auto set = read_set(argv[1 + paired], kNano);
  auto base = read_dump(argv[2 + paired], kNano);
  constexpr std::array<std::string_view, 5> ids{"code", "docs", "english", "languages", "agent"};
  require(set.size() == ids.size() && base.size() == ids.size(), "expected five Nano segments");
  for (size_t i = 0; i < ids.size(); ++i)
    require(set[i].id == ids[i] && set[i].tokens.size() == 1000 && !base[i].first && base[i].n() == 999 &&
                std::equal(base[i].target.begin(), base[i].target.end(), set[i].tokens.begin() + 1),
            "Nano reference does not match the set");
  if (paired) return ab(base, read_dump(argv[4], kNano), read_dump(argv[5], kNano), set);

  Options opt;
  opt.max_ctx = 4096;
  opt.routing_profile = argv[4];
  const auto cards = std::stoul(argv[5]), pieces = std::stoul(argv[6]), prefix = std::stoul(argv[7]);
  require(cards > 0 && cards <= kMaxCards && pieces <= UINT32_MAX && prefix < 999, "invalid Nano test options");
  opt.max_cards = uint32_t(cards);
  opt.arena_huge_pieces = uint32_t(pieces);
  opt.hugetlb_arena = pieces != 0;
  opt.prompt_chunk = prefix ? 512 : 0;
  opt.rare_on_cpu = false;
  auto dump = run(argv[3], opt, set, uint32_t(prefix));
  std::puts("Nano reference (diagnostic only; no calibrated gate)");
  compare(base, dump, set);
  write_dump(argv[8], dump, kNano);
  dump.pop_back();
  set.pop_back();
  base.pop_back();
  std::puts("Four text segments");
  compare(base, dump, set);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
