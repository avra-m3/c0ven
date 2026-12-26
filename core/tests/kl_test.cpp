// Teacher-forced KL and top-1 agreement against the target's BF16 checkpoint, with a quality gate for each target.
// Command lines, dump format and reference: docs/measurements/REFERENCE_OUTPUTS.md, "The KL set".
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <unordered_map>
#include <sstream>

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

namespace {

// Version 1 identifies the original Flash-Next dumps. Version 2 carries the checkpoint revision after K.
#ifdef TEST_QWEN4
constexpr uint32_t kVersion = 2;
constexpr char kRevision[] = "849378c8db0d4537b7c6731738147378729d8920";
// Set for UD-Q4_K_XL, the lowest quant supported (docs/TESTING.md, "Tolerances").
constexpr double kMaxKL = 0.120, kMinTop1 = 0.885;
#else
constexpr uint32_t kVersion = 1;
constexpr char kRevision[] = "";
constexpr double kMaxKL = 0.170, kMinTop1 = 0.835;  // set for IQ3_S (ADR-0054)
#endif
constexpr uint32_t kTop = 1024;

struct Seg {
  uint32_t first = 0, n = 0, k = 0;
  std::vector<int32_t> target, ids;
  std::vector<float> logp, lps;
  const int32_t *id(size_t i) const { return ids.data() + i * k; }
  const float *lp(size_t i) const { return lps.data() + i * k; }
};
using Dump = std::vector<Seg>;

Dump read_dump(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  EXPECT(f, "cannot read %s", path.c_str());
  char magic[8];
  uint32_t hdr[3];
  f.read(magic, 8).read(reinterpret_cast<char *>(hdr), sizeof hdr);
  EXPECT(f && std::string(magic, 8) == "C0KLDUMP" && hdr[0] == kVersion && hdr[2] > 0,
         "%s: expected a version %u dump for this model", path.c_str(), kVersion);
  std::string revision(sizeof kRevision - 1, '\0');
  f.read(revision.data(), (std::streamsize)revision.size());
  EXPECT(f && revision == kRevision, "%s: wrong checkpoint revision", path.c_str());
  Dump d(hdr[1]);
  for (auto &seg : d) {
    f.read(reinterpret_cast<char *>(&seg.first), 4).read(reinterpret_cast<char *>(&seg.n), 4);
    seg.k = hdr[2];
    seg.target.resize(seg.n), seg.logp.resize(seg.n), seg.ids.resize((size_t)seg.n * seg.k),
        seg.lps.resize((size_t)seg.n * seg.k);
    for (uint32_t i = 0; i < seg.n && f; i++) {
      f.read(reinterpret_cast<char *>(&seg.target[i]), 4).read(reinterpret_cast<char *>(&seg.logp[i]), 4);
      f.read(reinterpret_cast<char *>(seg.ids.data() + (size_t)i * seg.k), (std::streamsize)seg.k * 4);
      f.read(reinterpret_cast<char *>(seg.lps.data() + (size_t)i * seg.k), (std::streamsize)seg.k * 4);
    }
  }
  EXPECT(f && f.peek() == EOF, "%s: short or long", path.c_str());
  return d;
}

void write_dump(const std::string &path, const Dump &d) {
  std::ofstream f(path, std::ios::binary);
  const uint32_t hdr[3] = {kVersion, (uint32_t)d.size(), kTop};
  f.write("C0KLDUMP", 8).write(reinterpret_cast<const char *>(hdr), sizeof hdr);
  f.write(kRevision, sizeof kRevision - 1);
  for (auto &seg : d) {
    f.write(reinterpret_cast<const char *>(&seg.first), 4).write(reinterpret_cast<const char *>(&seg.n), 4);
    for (uint32_t i = 0; i < seg.n; i++) {
      f.write(reinterpret_cast<const char *>(&seg.target[i]), 4).write(reinterpret_cast<const char *>(&seg.logp[i]), 4);
      f.write(reinterpret_cast<const char *>(seg.id(i)), (std::streamsize)seg.k * 4);
      f.write(reinterpret_cast<const char *>(seg.lp(i)), (std::streamsize)seg.k * 4);
    }
  }
  EXPECT(f, "cannot write %s", path.c_str());
}

// KL(base || test) over the base's top K and the rest of the vocabulary as one bucket, a lower bound on the whole
// sum. A base token missing from the test's top K gets the test's K-th log-probability, an upper bound on its own;
// `bounded` is the base's probability on those tokens, `mass` the base's top K's share of its probability.
double kl(const Seg &b, size_t bi, const Seg &t, size_t ti, double &bounded, double &mass) {
  std::unordered_map<int32_t, float> q;
  q.reserve(t.k * 2);
  for (uint32_t k = 0; k < t.k; k++) q.emplace(t.id(ti)[k], t.lp(ti)[k]);
  double sum = 0, mp = 0, mq = 0;
  for (uint32_t k = 0; k < b.k; k++) {
    auto it = q.find(b.id(bi)[k]);
    const double lb = b.lp(bi)[k], lq = it != q.end() ? it->second : t.lp(ti)[t.k - 1];
    const double p = std::exp(lb);
    if (it == q.end()) bounded += p;
    sum += p * (lb - lq);
    mp += p;
    mq += std::exp(lq);
  }
  mass = mp;
  const double rp = 1 - mp, rq = std::max(1 - mq, 1e-12);
  if (rp > 1e-12) sum += rp * std::log(rp / rq);
  return std::max(sum, 0.0);
}

struct Stats {
  uint64_t n = 0, top1 = 0;
  double nll_b = 0, nll_t = 0, mass = 0, bounded = 0;
  std::vector<double> kls;
  void add(const Seg &b, size_t bi, const Seg &t, size_t ti) {
    n++;
    top1 += b.id(bi)[0] == t.id(ti)[0];
    nll_b -= b.logp[bi];
    nll_t -= t.logp[ti];
    double m = 0;
    kls.push_back(kl(b, bi, t, ti, bounded, m));
    mass += m;
  }
  double mean_kl() const {
    double s = 0;
    for (double k : kls) s += k;
    return n ? s / n : 0;
  }
  double p99_kl() const {
    if (kls.empty()) return 0;
    std::vector<double> v = kls;
    const size_t i = (size_t)std::ceil(0.99 * v.size()) - 1;
    std::nth_element(v.begin(), v.begin() + i, v.end());
    return v[i];
  }
  void print(const std::string &name) const {
    std::printf("%-10s %5llu positions  top-1 %6.2f%%  mean KL %.6f  p99 KL %.6f  perplexity %.4f base, %.4f test  "
                "base top K mass %.4f, %.4f outside the test's\n", name.c_str(), (unsigned long long)n,
                100.0 * top1 / n, mean_kl(), p99_kl(), std::exp(nll_b / n), std::exp(nll_t / n), mass / n,
                bounded / n);
  }
};

// The set's segments: each line's "id" and "tokens", as tools/kl_set.py writes them.
struct SetRow {
  std::string id;
  std::vector<int32_t> tokens;
};

std::vector<SetRow> read_set(const std::string &path) {
  std::vector<SetRow> v;
  std::ifstream f(path);
  EXPECT(f, "cannot read %s", path.c_str());
  for (std::string line; std::getline(f, line);) {
    const size_t i = line.find("\"id\":\""), p = line.find("\"tokens\":[");
    if (i == std::string::npos || p == std::string::npos) continue;
    SetRow r{line.substr(i + 6, line.find('"', i + 6) - i - 6), {}};
    std::istringstream in(line.substr(p + 10, line.find(']', p) - p - 10));
    for (std::string x; std::getline(in, x, ',');) r.tokens.push_back(std::stoi(x));
    v.push_back(r);
  }
  return v;
}

// The test's positions against the base's at the same positions; the base must hold every one of them.
Stats compare(const Dump &base, const Dump &test, const std::vector<SetRow> &set) {
  EXPECT(base.size() == test.size(), "%zu segments in the base, %zu in the test", base.size(), test.size());
  Stats all;
  for (size_t s = 0; s < base.size(); s++) {
    const Seg &b = base[s], &t = test[s];
    EXPECT(t.first >= b.first && t.first + t.n <= b.first + b.n,
           "segment %zu: the test's positions %u to %u are not all in the base", s, t.first, t.first + t.n);
    Stats st;
    for (size_t i = 0; i < t.n; i++) {
      const size_t bi = t.first - b.first + i;
      EXPECT(b.target[bi] == t.target[i], "segment %zu position %zu: targets differ", s, t.first + i);
      st.add(b, bi, t, i);
      all.add(b, bi, t, i);
    }
    st.print(s < set.size() ? set[s].id : "segment " + std::to_string(s));
  }
  all.print("all");
  return all;
}

int finish(const Stats &all, bool suffix_dump) {
  EXPECT(all.n && std::isfinite(all.mean_kl()) && std::isfinite(all.nll_b) && std::isfinite(all.nll_t),
         "no finite quality result");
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

// After against before, position by position over the same positions: the change in mean KL with a 95% interval
// (1.96 standard errors of the mean of the differences), and the positions whose top token each one matches alone.
int ab(const Dump &base, const Dump &before, const Dump &after, const std::vector<SetRow> &set) {
  EXPECT(before.size() == after.size(), "different segment counts");
  for (size_t i = 0; i < before.size(); i++)
    EXPECT(before[i].first == after[i].first && before[i].n == after[i].n,
           "segment %zu: different scored positions", i);
  std::printf("before\n");
  const Stats a = compare(base, before, set);
  std::printf("after\n");
  const Stats b = compare(base, after, set);
  EXPECT(a.n >= 2, "need at least two positions for a paired interval");
  double m = 0, v = 0;
  for (size_t i = 0; i < a.n; i++) m += b.kls[i] - a.kls[i];
  m /= (double)a.n;
  for (size_t i = 0; i < a.n; i++) v += (b.kls[i] - a.kls[i] - m) * (b.kls[i] - a.kls[i] - m);
  const double half = 1.96 * std::sqrt(v / (double)(a.n - 1) / (double)a.n);
  EXPECT(std::isfinite(m) && std::isfinite(half), "no finite paired interval");
  std::printf("mean KL %+.6f (95%% interval %+.6f to %+.6f), top-1 %+.2f points\n", m, m - half, m + half,
              100.0 * ((double)b.top1 - (double)a.top1) / (double)a.n);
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
      EXPECT(n > 0 && first + n <= row.tokens.size() - 1, "%s: window %u+%u has no target", row.id.c_str(), first, n);
      row.windows.emplace_back(first, n);
    }
    EXPECT(!row.windows.empty(), "%s: no windows", row.id.c_str());
    rows.push_back(std::move(row));
  }
  EXPECT(!rows.empty(), "%s: empty long set", path.c_str());
  return rows;
}

struct Scored {
  int32_t target = 0;
  float logp = 0;
  std::vector<int32_t> ids;
  std::vector<float> lps;
};

Scored score_position(const std::vector<float> &lg, int32_t target, std::vector<int32_t> &order,
                      const std::vector<Candidate> &cand, size_t position) {
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int32_t a, int32_t b) {
    return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
  });
  EXPECT(!cand.empty() && cand[0].token == order[0], "position %zu: the sampler's top token is not the logits'",
         position);
  const double mx = lg[order[0]];
  double sum = 0;
  for (float x : lg) sum += std::exp((double)x - mx);
  const double lse = mx + std::log(sum);
  Scored out;
  out.target = target;
  out.logp = (float)(lg[target] - lse);
  out.ids.reserve(kTop);
  out.lps.reserve(kTop);
  for (uint32_t k = 0; k < kTop; k++) out.ids.push_back(order[k]), out.lps.push_back((float)(lg[order[k]] - lse));
  return out;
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
      scored.emplace(p, score_position(lg, row.tokens[p + 1], order, cand, p));
      pos = p + 1;
    }
    for (const auto &[first, n] : row.windows) {
      Seg seg;
      seg.first = first;
      seg.n = n;
      seg.k = kTop;
      seg.target.resize(n), seg.logp.resize(n), seg.ids.resize((size_t)n * kTop), seg.lps.resize((size_t)n * kTop);
      for (uint32_t i = 0; i < n; i++) {
        const Scored &s = scored.at(first + i);
        seg.target[i] = s.target;
        seg.logp[i] = s.logp;
        std::copy(s.ids.begin(), s.ids.end(), seg.ids.begin() + (size_t)i * kTop);
        std::copy(s.lps.begin(), s.lps.end(), seg.lps.begin() + (size_t)i * kTop);
      }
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
  const Dump base = read_dump(base_path);
  size_t segments = 0, positions = 0;
  for (const auto &row : rows) {
    for (const auto &[first, n] : row.windows) {
      EXPECT(segments < base.size(), "the base dump has too few segments");
      EXPECT(base[segments].first == first && base[segments].n == n, "base segment %zu does not match %s", segments,
             row.id.c_str());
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
  if (argc > 5) write_dump(argv[5], uninterrupted);
  if (argc > 6) {
    const Dump restored = run_long_dump(model, rows, true);
    write_dump(argv[6], restored);
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--long") return long_main(argc, argv);
  if (argc >= 4 && mode == "--compare") {
    compare(read_dump(ref_path(argv[2])), read_dump(ref_path(argv[3])),
            argc > 4 ? read_set(argv[4]) : std::vector<SetRow>{});
    return 0;
  }
  if (argc >= 5 && mode == "--ab")
    return ab(read_dump(ref_path(argv[2])), read_dump(ref_path(argv[3])), read_dump(ref_path(argv[4])),
              argc > 5 ? read_set(argv[5]) : std::vector<SetRow>{});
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
  const auto set = read_set(argv[1]);
  const Dump base = read_dump(base_path);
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
    o.first = first, o.k = kTop;
    std::vector<int32_t> order(model.info().vocab);
    for (size_t i = first; i + 1 < tok.size(); i++) {
      const int32_t p1 = i >= 1 ? tok[i - 1] : kNoToken, p2 = i >= 2 ? tok[i - 2] : kNoToken;
      const auto cand = model.step(0, (uint32_t)i, tok[i], p1, p2);
      const auto lg = model.logits(0);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int32_t a, int32_t b) {
        return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
      });
      EXPECT(!cand.empty() && cand[0].token == order[0], "position %zu: the sampler's top token is not the logits'", i);
      const double mx = lg[order[0]];
      double sum = 0;
      for (float x : lg) sum += std::exp((double)x - mx);
      const double lse = mx + std::log(sum);
      o.target.push_back(tok[i + 1]);
      o.logp.push_back((float)(lg[tok[i + 1]] - lse));
      for (uint32_t k = 0; k < kTop; k++) o.ids.push_back(order[k]), o.lps.push_back((float)(lg[order[k]] - lse));
      o.n++;
    }
  }
  if (argc > 5) write_dump(argv[5], out);
  return finish(compare(base, out, set), argc > 5 && prompt > 1);
}
