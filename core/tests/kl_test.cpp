// Teacher-forced KL and top-1 agreement against the target's BF16 checkpoint, with a quality gate for each target.
// Command lines, dump format and reference: docs/measurements/REFERENCE_OUTPUTS.md, "The KL set".
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>

#include "kl_score.h"

#ifdef TEST_QWEN4
#include "models/qwen4/model.h"
namespace tested = engine::qwen4;
#else
#include "models/qwen4exp/model.h"
namespace tested = engine::qwen4exp;
#endif
#include "test_util.h"
#include "util/json.h"

using namespace engine;
using namespace test::kl;

namespace {

#ifdef TEST_QWEN4
constexpr Format kFormat = kQwen4;
// Set for UD-Q4_K_XL, the lowest quant supported (docs/TESTING.md, "Tolerances").
constexpr double kMaxKL = 0.120, kMinTop1 = 0.885;
#else
constexpr Format kFormat = kFlash;
constexpr double kMaxKL = 0.170, kMinTop1 = 0.835;  // set for IQ3_S (ADR-0054)
#endif

int finish(const Stats &all, bool suffix_dump) {
  // The gates are calibrated on the full set. A prompt dump covers only the suffix scored by --ab.
  if (suffix_dump) {
    std::puts("Prompt suffix dump: compare matching positions with --ab");
    return 0;
  }
  EXPECT(all.mean_kl() <= kMaxKL && (double)all.top1 / all.n >= kMinTop1,
         "outside the gate (mean KL at most %.3f, top-1 at least %.1f%%)", kMaxKL, 100 * kMinTop1);
  std::printf("PASS\n");
  return 0;
}

std::string ref_path(const std::string &name) {
  const char *d = std::getenv("FLASH_REF_DIR");
#ifdef KL_REFERENCE_DIR
  if (!d && name == "kl-base-bf16.bin") d = KL_REFERENCE_DIR;
#endif
  return name.find('/') == std::string::npos && d ? std::string(d) + "/" + name : name;
}

// Long-position references (docs/TESTING.md, "Test data"): one row per prompt prefix, with the scored windows in the
// dump. The dump stores one segment per window, in row order and window order.
struct LongRow {
  std::string id, family;
  uint32_t prefix_len = 0;
  std::vector<int32_t> tokens;
  std::vector<std::pair<uint32_t, uint32_t>> windows;
};

std::vector<LongRow> read_long_set(const std::string &path) {
  std::ifstream f(path);
  EXPECT(f, "cannot read %s", path.c_str());
  std::vector<LongRow> rows;
  for (std::string line; std::getline(f, line);) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    const Json root = parse_json(line);
    LongRow row;
    row.id = root.at("id").string;
    row.family = root.at("family").string;
    row.prefix_len = (uint32_t)root.at("prefix_len").number;
    for (const auto &t : root.at("tokens").array) row.tokens.push_back((int32_t)t.number);
    EXPECT(row.tokens.size() == (size_t)row.prefix_len + 1024,
           "%s: expected %u tokens plus a 1,024-token continuation", row.id.c_str(), row.prefix_len);
    for (const auto &w : root.at("windows").array) {
      EXPECT(w.array.size() == 2, "%s: a window is [first, n]", row.id.c_str());
      const uint32_t first = (uint32_t)w.array[0].number, n = (uint32_t)w.array[1].number;
      EXPECT(n > 0 && size_t(first) + n <= row.tokens.size() - 1,
             "%s: window %u+%u has no target", row.id.c_str(), first, n);
      row.windows.emplace_back(first, n);
    }
    EXPECT(!row.windows.empty(), "%s: no windows", row.id.c_str());
    rows.push_back(std::move(row));
  }
  EXPECT(!rows.empty(), "%s: empty long set", path.c_str());
  return rows;
}

Dump run_long_dump(tested::Model &model, const std::vector<LongRow> &rows, bool restore) {
  Dump out;
  std::vector<int32_t> order(model.info().vocab);
  for (const auto &row : rows) {
    model.reset_slot(0);
    bool has_boundary = false, restored = false;
    uint32_t boundary = 0;
    if (row.prefix_len != 4096) {
      boundary = ((row.prefix_len - 1) / 16384) * 16384;
      has_boundary = boundary > 0;
    }
    std::vector<uint32_t> required;
    for (const auto &[first, n] : row.windows)
      for (uint32_t i = 0; i < n; i++) required.push_back(first + i);
    std::sort(required.begin(), required.end());
    required.erase(std::unique(required.begin(), required.end()), required.end());
    std::map<uint32_t, Scored> scored;
    uint32_t pos = 0;
    for (uint32_t p : required) {
      while (pos < p) {
        const uint32_t len = std::min<uint32_t>(model.prompt_chunk(), p - pos);
        model.prompt(0, pos, row.tokens.data() + pos, len, pos >= 1 ? row.tokens[pos - 1] : kNoToken,
                     pos >= 2 ? row.tokens[pos - 2] : kNoToken);
        pos += len;
      }
      if (restore && has_boundary && !restored && p == boundary) {
        std::vector<uint8_t> state(model.slot_state_bytes());
        model.save_slot(0, state.data());
        model.reset_slot(0);
        model.load_slot(0, state.data());
        restored = true;
      }
      const int32_t p1 = p >= 1 ? row.tokens[p - 1] : kNoToken, p2 = p >= 2 ? row.tokens[p - 2] : kNoToken;
      const auto cand = model.step(0, p, row.tokens[p], p1, p2);
      const auto lg = model.logits(0);
      scored.emplace(p, score_position(lg, row.tokens[p + 1], order, cand.empty() ? -1 : cand.front().token, p));
      pos = p + 1;
    }
    for (const auto &[first, n] : row.windows) {
      Seg seg;
      seg.first = first;
      for (uint32_t i = 0; i < n; i++) seg.append(scored.at(first + i));
      out.push_back(std::move(seg));
    }
  }
  return out;
}

int long_main(int argc, char **argv) {
  EXPECT(argc >= 4, "usage: kl_test --long <set> <base dump> [cards] [dump] [restored dump]");
  if (test::gpus() == 0) return test::no_gpu();
#ifdef TEST_QWEN4
  constexpr const char *kFamily = "qwen4";
  const char *file = std::getenv("QWEN4_35B_GGUF");
  if (!file || !*file) return test::skip("set QWEN4_35B_GGUF");
  const std::string path = file;
#else
  constexpr const char *kFamily = "flash-next";
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
#endif
  const std::string base_path = ref_path(argv[3]);
  if (!std::ifstream(base_path)) return test::skip("the base dump is missing: " + base_path);
  const std::vector<LongRow> all_rows = read_long_set(argv[2]);
  std::vector<LongRow> rows;
  for (const auto &row : all_rows) {
    EXPECT(row.family == "flash-next" || row.family == "qwen4", "%s: unknown family %s", row.id.c_str(),
           row.family.c_str());
    if (row.family == kFamily) rows.push_back(row);
  }
  EXPECT(!rows.empty(), "%s: no rows for %s", argv[2], kFamily);
  const Dump base = read_dump(base_path, kFormat);
  size_t segments = 0, positions = 0;
  for (const auto &row : rows) {
    for (const auto &[first, n] : row.windows) {
      EXPECT(segments < base.size(), "the base dump has too few segments");
      EXPECT(base[segments].first == first && base[segments].n() == n,
             "base segment %zu does not match %s", segments, row.id.c_str());
      EXPECT(std::equal(base[segments].target.begin(), base[segments].target.end(), row.tokens.begin() + first + 1),
             "base targets differ from %s at window %u", row.id.c_str(), first);
      segments++;
      positions += n;
    }
  }
  EXPECT(segments == base.size(), "the base dump has %zu segments, the set has %zu", base.size(), segments);
  uint32_t max_ctx = 0;
  for (const auto &row : rows) max_ctx = std::max<uint32_t>(max_ctx, (uint32_t)row.tokens.size());
  Options opt;
  opt.hugetlb_arena = true;
  opt.max_cards = argc > 4 ? (uint32_t)std::stoul(argv[4]) : 2;
  opt.max_ctx = std::max<uint32_t>(4096, ((max_ctx + 3) / 4) * 4);
  if (const char *kr = std::getenv("FLASH_KV_RESIDENT")) {
    opt.kv_resident = (uint32_t)std::stoul(kr);
    opt.max_ctx = std::max(opt.max_ctx, 2 * opt.kv_resident);
  }
  tested::Model model(path, opt);
  std::printf("loaded in %.1f s: %u card(s), %u experts per layer cached\n", model.info().seconds, model.info().cards,
              model.info().experts_per_layer);
  std::printf("long set: %zu rows, %zu windows, %zu positions, context %u\n", rows.size(), segments, positions,
              opt.max_ctx);
  const Dump uninterrupted = run_long_dump(model, rows, false);
  if (argc > 5) write_dump(argv[5], uninterrupted, kFormat);
  if (argc > 6) {
    const Dump restored = run_long_dump(model, rows, true);
    write_dump(argv[6], restored, kFormat);
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) try {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--long") return long_main(argc, argv);
  if (argc >= 4 && mode == "--compare") {
    compare(read_dump(ref_path(argv[2]), kFormat), read_dump(ref_path(argv[3]), kFormat),
            argc > 4 ? read_set(argv[4], kFormat) : std::vector<SetRow>{});
    return 0;
  }
  if (argc >= 5 && mode == "--ab")
    return ab(read_dump(ref_path(argv[2]), kFormat), read_dump(ref_path(argv[3]), kFormat),
              read_dump(ref_path(argv[4]), kFormat), argc > 5 ? read_set(argv[5], kFormat) : std::vector<SetRow>{});
  EXPECT(argc >= 3, "usage: kl_test <set> <base dump> [cards] [prompt tokens] [dump to write]\n"
                    "       kl_test --compare <base dump> <dump> [set]\n"
                    "       kl_test --ab <base dump> <before> <after> [set]");
  if (test::gpus() == 0) return test::no_gpu();
#ifdef TEST_QWEN4
  const char *file = std::getenv("QWEN4_35B_GGUF");
  if (!file || !*file) return test::skip("set QWEN4_35B_GGUF");
  const std::string path = file;
#else
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
#endif
  const std::string base_path = ref_path(argv[2]);
  if (!std::ifstream(base_path)) return test::skip("the base dump is missing: " + base_path);
  const auto set = read_set(argv[1], kFormat);
  const Dump base = read_dump(base_path, kFormat);
  EXPECT(!set.empty() && set.size() == base.size(), "%zu segments in the set, %zu in the base", set.size(),
         base.size());
  const uint32_t prompt = argc > 4 ? (uint32_t)std::stoul(argv[4]) : 0;

  Options opt;
  opt.hugetlb_arena = true;
  opt.max_cards = argc > 3 ? (uint32_t)std::stoul(argv[3]) : 2;
  opt.max_ctx = 4096;
  opt.prompt_chunk = prompt ? 512 : 0;
  // FLASH_KV_RESIDENT=<cells>: KV streaming (ADR-0008, item 3) with that many cells a slot resident, in a context
  // twice that, so the decode path claims and gathers every page it reads.
  if (const char *kr = std::getenv("FLASH_KV_RESIDENT")) {
    opt.kv_resident = (uint32_t)std::stoul(kr);
    opt.max_ctx = std::max(opt.max_ctx, 2 * opt.kv_resident);
  }
  tested::Model model(path, opt);
  std::printf("loaded in %.1f s: %u card(s), %u experts per layer cached\n", model.info().seconds, model.info().cards,
              model.info().experts_per_layer);

  Dump out(set.size());
  for (size_t s = 0; s < set.size(); s++) {
    const auto &tok = set[s].tokens;
    EXPECT(prompt < tok.size(), "%u prompt tokens, segment %zu has %zu", prompt, s, tok.size());
    model.reset_slot(0);
    // The prompt path reads the tokens before the first scored position, the decode path the rest.
    const uint32_t first = prompt ? prompt - 1 : 0;
    for (uint32_t at = 0; at < first;) {
      const uint32_t len = std::min(first - at, model.prompt_chunk());
      model.prompt(0, at, tok.data() + at, len, at >= 1 ? tok[at - 1] : kNoToken,
                   at >= 2 ? tok[at - 2] : kNoToken);
      at += len;
    }
    Seg &o = out[s];
    o.first = first;
    std::vector<int32_t> order(model.info().vocab);
    for (size_t i = first; i + 1 < tok.size(); i++) {
      const int32_t p1 = i >= 1 ? tok[i - 1] : kNoToken, p2 = i >= 2 ? tok[i - 2] : kNoToken;
      const auto cand = model.step(0, (uint32_t)i, tok[i], p1, p2);
      const auto lg = model.logits(0);
      o.append(score_position(lg, tok[i + 1], order, cand.empty() ? -1 : cand.front().token, i));
    }
  }
  if (argc > 5) write_dump(argv[5], out, kFormat);
  return finish(compare(base, out, set), argc > 5 && prompt > 1);
} catch (const std::exception &e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
