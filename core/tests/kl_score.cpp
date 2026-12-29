#include "kl_score.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "util/json.h"

namespace test::kl {

namespace {

void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

bool valid(int32_t id, Format format) { return id >= 0 && uint32_t(id) < format.vocab; }

void validate(const Seg &seg, Format format) {
  const size_t n = seg.n();
  require(n && n <= UINT32_MAX - seg.first && seg.logp.size() == n &&
              seg.ids.size() == n * kTop && seg.lps.size() == n * kTop,
          "invalid score dimensions");
  std::vector<uint32_t> seen(format.vocab);
  for (size_t i = 0; i < n; ++i) {
    require(valid(seg.target[i], format) && std::isfinite(seg.logp[i]), "invalid target or log probability");
    for (size_t k = 0; k < kTop; ++k) {
      int32_t id = seg.id(i)[k];
      float lp = seg.lp(i)[k];
      if (!valid(id, format) || seen[id] == i + 1 || !std::isfinite(lp) || (k && lp > seg.lp(i)[k - 1]))
        throw std::runtime_error("invalid top K at position " + std::to_string(seg.first + i));
      seen[id] = uint32_t(i + 1);
    }
  }
}

constexpr size_t kRowBytes = (1 + kTop) * (sizeof(int32_t) + sizeof(float));

}  // namespace

void Seg::append(const Scored &row) {
  require(row.ids.size() == kTop && row.lps.size() == kTop, "short score row");
  target.push_back(row.target);
  logp.push_back(row.logp);
  ids.insert(ids.end(), row.ids.begin(), row.ids.end());
  lps.insert(lps.end(), row.lps.begin(), row.lps.end());
}

std::vector<SetRow> read_set(const std::string &path, Format format) {
  std::ifstream f(path);
  require(f.good(), "cannot read " + path);
  std::vector<SetRow> out;
  std::set<std::string> ids;
  for (std::string line; std::getline(f, line);) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    auto root = engine::parse_json(line, true);
    SetRow row{root.at("id").string, {}};
    require(!row.id.empty() && ids.insert(row.id).second, path + ": empty or duplicate segment ID");
    for (const auto &token : root.at("tokens").array) {
      if (token.kind != engine::Json::Kind::Number || !(token.number >= 0 && token.number < format.vocab) ||
          std::floor(token.number) != token.number)
        throw std::runtime_error(path + ": invalid token in " + row.id);
      row.tokens.push_back(int32_t(token.number));
    }
    require(row.tokens.size() >= 2 && row.tokens.size() <= UINT32_MAX, path + ": invalid segment length");
    out.push_back(std::move(row));
  }
  require(f.eof() && !out.empty(), path + ": empty or unreadable set");
  return out;
}

Dump read_dump(const std::string &path, Format format) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  require(f.good(), "cannot read " + path);
  const auto end = f.tellg();
  f.seekg(0);
  char magic[8];
  uint32_t hdr[3];
  f.read(magic, 8).read(reinterpret_cast<char *>(hdr), sizeof hdr);
  require(f && std::string_view(magic, 8) == "C0KLDUMP" && hdr[0] == format.version && hdr[2] == kTop,
          path + ": wrong dump format");
  std::string revision(format.revision.size(), '\0');
  f.read(revision.data(), (std::streamsize)revision.size());
  require(f && revision == format.revision, path + ": wrong checkpoint revision");
  // A corrupt row count must not become a multi-gigabyte allocation before a short read fails.
  require(hdr[1] && hdr[1] <= size_t(end - f.tellg()) / (8 + kRowBytes), path + ": invalid segment count");
  Dump dump(hdr[1]);
  for (auto &seg : dump) {
    uint32_t n;
    f.read(reinterpret_cast<char *>(&seg.first), 4).read(reinterpret_cast<char *>(&n), 4);
    require(f && n && n <= UINT32_MAX - seg.first && n <= size_t(end - f.tellg()) / kRowBytes,
            path + ": invalid position count");
    seg.target.resize(n);
    seg.logp.resize(n);
    seg.ids.resize(size_t(n) * kTop);
    seg.lps.resize(size_t(n) * kTop);
    for (size_t i = 0; i < n; ++i) {
      f.read(reinterpret_cast<char *>(&seg.target[i]), 4).read(reinterpret_cast<char *>(&seg.logp[i]), 4);
      f.read(reinterpret_cast<char *>(seg.ids.data() + i * kTop), kTop * 4);
      f.read(reinterpret_cast<char *>(seg.lps.data() + i * kTop), kTop * 4);
    }
    require(f.good(), path + ": short dump");
    validate(seg, format);
  }
  require(f.tellg() == end, path + ": trailing bytes");
  return dump;
}

void write_dump(const std::string &path, const Dump &dump, Format format) {
  require(!dump.empty() && dump.size() <= UINT32_MAX, "invalid segment count");
  for (const auto &seg : dump) validate(seg, format);
  std::ofstream f(path, std::ios::binary);
  const uint32_t hdr[3] = {format.version, uint32_t(dump.size()), kTop};
  f.write("C0KLDUMP", 8).write(reinterpret_cast<const char *>(hdr), sizeof hdr);
  f.write(format.revision.data(), (std::streamsize)format.revision.size());
  for (const auto &seg : dump) {
    const auto n = uint32_t(seg.n());
    f.write(reinterpret_cast<const char *>(&seg.first), 4).write(reinterpret_cast<const char *>(&n), 4);
    for (size_t i = 0; i < n; ++i) {
      f.write(reinterpret_cast<const char *>(&seg.target[i]), 4).write(reinterpret_cast<const char *>(&seg.logp[i]), 4);
      f.write(reinterpret_cast<const char *>(seg.id(i)), kTop * 4);
      f.write(reinterpret_cast<const char *>(seg.lp(i)), kTop * 4);
    }
  }
  f.close();
  require(f.good(), "cannot write " + path);
}

namespace {

// KL(base || test) over the base's top K and the rest of the vocabulary as one bucket, a lower bound on the whole
// sum. A base token missing from the test's top K gets the test's K-th log-probability, an upper bound on its own;
// `bounded` is the base's probability on those tokens, `mass` the base's top K's share of its probability.
double kl(const Seg &b, size_t bi, const Seg &t, size_t ti, double &bounded, double &mass) {
  std::unordered_map<int32_t, float> q;
  q.reserve(kTop * 2);
  for (uint32_t k = 0; k < kTop; k++) q.emplace(t.id(ti)[k], t.lp(ti)[k]);
  double sum = 0, mp = 0, mq = 0;
  for (uint32_t k = 0; k < kTop; k++) {
    auto it = q.find(b.id(bi)[k]);
    const double lb = b.lp(bi)[k], lq = it != q.end() ? it->second : t.lp(ti)[kTop - 1];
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

}  // namespace

void Stats::add(const Seg &b, size_t bi, const Seg &t, size_t ti) {
  n++;
  top1 += b.id(bi)[0] == t.id(ti)[0];
  nll_b -= b.logp[bi];
  nll_t -= t.logp[ti];
  double m = 0;
  kls.push_back(kl(b, bi, t, ti, bounded, m));
  mass += m;
}

double Stats::mean_kl() const {
  double s = 0;
  for (double k : kls) s += k;
  return n ? s / n : 0;
}

double Stats::p99_kl() const {
  if (kls.empty()) return 0;
  std::vector<double> v = kls;
  const size_t i = (size_t)std::ceil(0.99 * v.size()) - 1;
  std::nth_element(v.begin(), v.begin() + i, v.end());
  return v[i];
}

void Stats::print(const std::string &name) const {
  std::printf("%-10s %5llu positions  top-1 %6.2f%%  mean KL %.6f  p99 KL %.6f  perplexity %.4f base, %.4f test  "
              "base top K mass %.4f, %.4f outside the test's\n", name.c_str(), (unsigned long long)n,
              100.0 * top1 / n, mean_kl(), p99_kl(), std::exp(nll_b / n), std::exp(nll_t / n), mass / n,
              bounded / n);
}

Scored score_position(std::span<const float> lg, int32_t target, std::vector<int32_t> &order,
                      int32_t sampled_top, size_t position) {
  if (lg.size() < kTop || lg.size() != order.size() || target < 0 || size_t(target) >= lg.size() ||
      !std::all_of(lg.begin(), lg.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("invalid logits or target at position " + std::to_string(position));
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int32_t a, int32_t b) {
    return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
  });
  if (sampled_top != order[0])
    throw std::runtime_error("sampled token differs from logits at position " + std::to_string(position));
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

Stats compare(const Dump &base, const Dump &test, const std::vector<SetRow> &set) {
  require(!base.empty() && base.size() == test.size() && (set.empty() || set.size() == base.size()),
          "different segment counts");
  Stats all;
  for (size_t s = 0; s < base.size(); s++) {
    const Seg &b = base[s], &t = test[s];
    const std::string name = set.empty() ? "segment " + std::to_string(s) : set[s].id;
    require(t.n() && t.first >= b.first && t.first + t.n() <= b.first + b.n(),
            name + ": test positions outside the base");
    if (!set.empty()) {
      const auto &tokens = set[s].tokens;
      require(t.first + t.n() + 1 == tokens.size() && b.first + b.n() + 1 == tokens.size(),
              name + ": missing positions");
      require(std::equal(b.target.begin(), b.target.end(), tokens.begin() + b.first + 1),
              name + ": base targets disagree with set");
    }
    Stats st;
    for (size_t i = 0; i < t.n(); i++) {
      const size_t bi = t.first - b.first + i;
      if (b.target[bi] != t.target[i])
        throw std::runtime_error(name + ": targets differ at position " + std::to_string(t.first + i));
      st.add(b, bi, t, i);
      all.add(b, bi, t, i);
    }
    st.print(name);
  }
  all.print("all");
  require(all.n && std::isfinite(all.mean_kl()) && std::isfinite(all.nll_b) && std::isfinite(all.nll_t),
          "no finite quality result");
  return all;
}

// After against before, position by position over the same positions: the change in mean KL with a 95% interval
// (1.96 standard errors of the mean of the differences), and the positions whose top token each one matches alone.
int ab(const Dump &base, const Dump &before, const Dump &after, const std::vector<SetRow> &set) {
  require(before.size() == after.size(), "different segment counts");
  for (size_t i = 0; i < before.size(); i++)
    require(before[i].first == after[i].first && before[i].n() == after[i].n(),
           "different scored positions");
  std::printf("before\n");
  const Stats a = compare(base, before, set);
  std::printf("after\n");
  const Stats b = compare(base, after, set);
  require(a.n >= 2, "need at least two positions for a paired interval");
  double m = 0, v = 0;
  for (size_t i = 0; i < a.n; i++) m += b.kls[i] - a.kls[i];
  m /= (double)a.n;
  for (size_t i = 0; i < a.n; i++) v += (b.kls[i] - a.kls[i] - m) * (b.kls[i] - a.kls[i] - m);
  const double half = 1.96 * std::sqrt(v / (double)(a.n - 1) / (double)a.n);
  require(std::isfinite(m) && std::isfinite(half), "no finite paired interval");
  std::printf("mean KL %+.6f (95%% interval %+.6f to %+.6f), top-1 %+.2f points\n", m, m - half, m + half,
              100.0 * ((double)b.top1 - (double)a.top1) / (double)a.n);
  return 0;
}

}  // namespace test::kl
