#include "api/lookup.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace engine {

namespace {

uint64_t key(int32_t a, int32_t b, int32_t c) {
  return ((uint64_t)(uint32_t)a << 42) ^ ((uint64_t)(uint32_t)b << 21) ^ (uint64_t)(uint32_t)c;
}

// A window of r rows' time from the widths seen (at[w] > 0, w from 1 to widths - 1), for WindowTimes and RoundTimes
// alike: as lookup.h describes it. 0 while none is seen.
double width_ms(const double *at, uint32_t widths, uint32_t r) {
  r = std::min(r, widths - 1);
  if (r == 0) return 0;
  if (at[r] > 0) return at[r];
  uint32_t lo = r, hi = r;
  while (lo > 0 && at[lo] == 0) lo--;
  while (hi < widths && at[hi] == 0) hi++;
  if (lo > 0 && hi < widths) return at[lo] + (at[hi] - at[lo]) * (r - lo) / (hi - lo);
  if (lo > 0) {
    // Past the widest seen: on a line from the widest, so the fixed part of a window is not scaled with the rows. Times
    // in proportion to the rows overprice a wide window, and a width never chosen is never measured. The gentler of
    // the two slopes, so one slow round at the widest does not price every wider width out.
    uint32_t below = lo - 1, narrowest = 1;
    while (below > 0 && at[below] == 0) below--;
    if (below == 0) return at[lo] * r / lo;
    while (at[narrowest] == 0) narrowest++;
    const double slope = std::min((at[lo] - at[below]) / (lo - below), (at[lo] - at[narrowest]) / (lo - narrowest));
    return at[lo] + std::max(0.0, slope) * (r - lo);
  }
  if (hi == widths) return 0;
  // Below the narrowest seen: on the line through the two narrowest seen, no dearer than the narrowest and no less
  // than in proportion to the rows. A width priced too high is never run, so never timed.
  uint32_t above = hi + 1;
  while (above < widths && at[above] == 0) above++;
  if (above == widths) return at[hi];
  const double line = at[hi] - (at[above] - at[hi]) / (above - hi) * (hi - r);
  return std::max(at[hi] * r / hi, std::min(at[hi], line));
}

}  // namespace

std::vector<int32_t> Lookup::drafts(const std::vector<int32_t> &t, int32_t next, uint32_t cap,
                                     const std::function<bool(int32_t)> &stop) {
  index(t);
  std::vector<int32_t> d;
  const uint32_t p = (uint32_t)t.size();  // next's position
  if (p < 2 || cap == 0) return d;
  auto tok = [&](uint32_t i) { return i < p ? t[i] : next; };
  auto it = ends_.find(key(t[p - 2], t[p - 1], next));
  if (it == ends_.end()) return d;
  const std::vector<uint32_t> &ends = it->second;
  uint32_t best = 0, len = 0;
  for (size_t i = ends.size(), seen = 0; i > 0 && seen < 4; i--, seen++) {
    const uint32_t e = ends[i - 1];
    uint32_t n = 3;
    while (n < 64 && e >= n && tok(e - n) == tok(p - n)) n++;
    if (n > len) best = e, len = n;
  }
  if (len < kLookupMin) return d;
  for (uint32_t j = best + 1; j <= p && d.size() < cap && !stop(tok(j)); j++) d.push_back(tok(j));
  return d;
}

void Lookup::index(const std::vector<int32_t> &t) {
  if (indexed_ > t.size()) ends_.clear(), indexed_ = 0;
  for (; indexed_ < t.size(); indexed_++)
    if (indexed_ >= 2) ends_[key(t[indexed_ - 2], t[indexed_ - 1], t[indexed_])].push_back(indexed_);
}

void WindowTimes::add(uint32_t rows, double ms) {
  if (rows == 0 || rows >= kWidths) return;
  double &m = ms_[rows];
  m = n_[rows]++ < 2 ? ms : m + (ms - m) / 16;
}

double WindowTimes::ms(uint32_t rows) const { return width_ms(ms_, kWidths, rows); }

void RoundTimes::add(uint32_t rows, double ms, uint32_t misses) {
  if (rows == 0 || rows >= kWidths) return;
  Sums &s = w_[rows];
  const double raw_ms = ms, m = misses;
  if (s.rounds++ > 0) {
    // Misses explain their own cost. Only the rest of a slow round is a stall to hold back.
    const double mean = s.t / s.n, expected = mean + miss_ms_ * (m - s.m / s.n);
    const double limit = std::max(0.0, expected) + (s.rounds == 2 ? 0.5 : 0.85) * mean;
    // The first round may hold the first run of the width's lists.
    if (s.rounds == 2 && ms <= limit) s = Sums{.rounds = 2};
    ms = std::min(ms, limit);
  }
  const double keep = 1.0 - 1.0 / 16;
  s.n = s.n * keep + 1, s.m = s.m * keep + m, s.t = s.t * keep + ms;
  s.mm = s.mm * keep + m * m, s.mt = s.mt * keep + m * ms, s.tt = s.tt * keep + ms * ms;
  s.raw_n = s.raw_n * keep + 1, s.raw_t = s.raw_t * keep + raw_ms;
  last_[rows] = ++rounds_;
  const double r = m / rows, x = std::log(rows);
  row_log_ = misses_row_ < 0 ? x : row_log_ + (x - row_log_) / 8;
  misses_row_ = misses_row_ < 0 ? r : misses_row_ + (r - misses_row_) / 8;
  if (distinct_) {
    Growth &g = growth_;
    const double old = 1.0 - 1.0 / 32, y = std::log1p(m);
    g.n = g.n * old + 1, g.x = g.x * old + x, g.y = g.y * old + y;
    g.xx = g.xx * old + x * x, g.xy = g.xy * old + x * y;
    power_ = g.power(1);
  }
  refresh();
}

double RoundTimes::Growth::power(double prior) const {
  // The prior holds until the rounds' widths differ enough to tell the rows' part from the text's.
  constexpr double kPrior = 0.1;
  if (n <= 0) return prior;
  return std::clamp((xy - x * y / n + kPrior * prior) / (xx - x * x / n + kPrior), 0.0, 1.0);
}

double RoundTimes::misses(uint32_t rows) const {
  const double linear = misses_row() * rows;
  return power_ == 1 || rows == 0 ? linear : linear * std::exp((power_ - 1) * (std::log(rows) - row_log_));
}

void RoundTimes::refresh() {
  double num = 0, den = 0, tt = 0, dof = -1;
  seen_ = 0;
  for (uint32_t w = 1; w < kWidths; w++) {
    const Sums &s = w_[w];
    if (s.rounds < 2) continue;
    seen_++;
    num += s.mt - s.m * s.t / s.n;
    den += s.mm - s.m * s.m / s.n;
    tt += s.tt - s.t * s.t / s.n;
    dof += s.n - 1;
  }
  miss_ms_ = 0;
  if (den > 0 && dof > 0) {
    const double c = num / den, se = std::sqrt(std::max(0.0, tt - c * num) / dof / den);
    miss_ms_ = std::max(0.0, c - se);
    // Misses cannot explain more than 75% of any timed width's mean duration; this prevents a single
    // host latency spike from collapsing net times to zero and pricing windows purely linearly.
    for (uint32_t w = 1; w < kWidths; w++)
      if (w_[w].rounds >= 2 && w_[w].m > 0) miss_ms_ = std::min(miss_ms_, 0.75 * w_[w].t / w_[w].m);
  }
  double at[kWidths] = {};
  for (uint32_t w = 1; w < kWidths; w++)
    if (w_[w].rounds >= 2) at[w] = std::max(1e-3, (w_[w].t - miss_ms_ * w_[w].m) / w_[w].n);
  price(at);
}

void RoundTimes::price(double (&at)[kWidths]) {
  // A width never dearer than a wider one seen.
  for (uint32_t w = kWidths - 1, wider = 0; w > 0; w--) {
    if (at[w] == 0) continue;
    if (wider) at[w] = std::min(at[w], at[wider]);
    wider = w;
  }
  for (uint32_t r = 0; r < kWidths; r++) net_[r] = width_ms(at, kWidths, r);
}

RoundTimes RoundTimes::over(const RoundTimes &pool) const {
  RoundTimes out = *this;
  if (pool.rounds_ == 0) return out;
  out.miss_ms_ = pool.miss_ms_, out.seen_ = pool.seen_;
  out.power_ = distinct_ ? growth_.power(pool.power_) : 1;
  const double own = rounds_ / (rounds_ + 1.0);
  out.misses_row_ = pool.misses_row_ + (misses_row_ - pool.misses_row_) * own;
  out.row_log_ = pool.row_log_ + (row_log_ - pool.row_log_) * own;
  // What these rounds take past the pool's net times: at each width, and over all with a round's weight on nothing.
  double past[kWidths] = {}, sum = 0, n = 1;
  for (uint32_t w = 1; w < kWidths; w++) {
    const Sums &s = w_[w];
    if (s.rounds == 0 || !pool.timed(w)) continue;
    past[w] = (s.t - out.miss_ms_ * s.m) / s.n - pool.net(w);
    sum += s.n * past[w], n += s.n;
  }
  double at[kWidths] = {};
  for (uint32_t w = 1; w < kWidths; w++)
    if (pool.timed(w))
      at[w] = std::max(1e-3, pool.net(w) + sum / n + (past[w] - sum / n) * w_[w].n / (w_[w].n + 1));
  out.price(at);
  return out;
}

void DraftOdds::lookup_round(uint32_t accepted, uint32_t drafts) {
  lookup_accepted = 0.9 * lookup_accepted + accepted;
  lookup_failed = 0.9 * lookup_failed + (accepted < drafts ? 1 : 0);
}

void DraftOdds::layer_round(uint32_t accepted, uint32_t drafts, uint32_t asked, uint32_t generated, bool prob_stop) {
  // The drafts checked: those accepted and the first one rejected; the ones after it say nothing of the acceptance.
  // A round asked for drafts of which none were made leaves them be.
  const uint32_t made = generated == ~0u ? drafts : generated;
  if (drafts > 0 || asked == 0) {
    layer_accepted = 0.9 * layer_accepted + 0.1 * accepted;
    layer_offered = 0.9 * layer_offered + 0.1 * std::min(drafts, accepted + 1);
  }
  // The places checked: the same. The places tried: those asked for up to the first the draft layer did not make,
  // counting a failure past made only when drafting stopped on probability rather than verification truncation.
  const uint32_t checked = std::min(drafts, accepted + 1);
  const uint32_t tried = std::min(asked, prob_stop ? made + 1 : made);
  first_checks += checked > 0 || tried > 0;
  for (uint32_t i = 0; i < std::min(checked, kOddsPlaces); i++) {
    place_checked[i] = 0.9 * place_checked[i] + 0.1;
    place_accepted[i] = 0.9 * place_accepted[i] + (i < accepted ? 0.1 : 0.0);
  }
  for (uint32_t i = 0; i < std::min(tried, kOddsPlaces); i++) {
    place_tried[i] = 0.9 * place_tried[i] + 0.1;
    place_made[i] = 0.9 * place_made[i] + (i < made ? 0.1 : 0.0);
  }
}

double DraftOdds::layer_expected(uint32_t k) const {
  const double p = layer_offered > 0 ? std::min(1.0, layer_accepted / layer_offered) : 0.0;
  double e = 0, pi = 1;
  for (uint32_t i = 0; i < k; i++) e += (pi *= p);
  return e;
}

double DraftOdds::place_expected(uint32_t k) const {
  // A place's acceptance and share made: its rounds' (a weight of 1 less 0.9 to the power of their number), and the
  // place before it's for the rest.
  double p = layer_offered > 0 ? std::min(1.0, layer_accepted / layer_offered) : 0.0, m = 1;
  double e = 0, pi = 1;
  for (uint32_t i = 0; i < k; i++) {
    if (i < kOddsPlaces) {
      p = place_accepted[i] + (1 - place_checked[i]) * p;
      m = place_made[i] + (1 - place_tried[i]) * m;
    }
    e += (pi *= p * m);
  }
  return e;
}

double DraftOdds::place_drafts(uint32_t k) const {
  const std::vector<double> c = drafts_made(k);
  double e = 0;
  for (uint32_t j = 1; j <= k; j++) e += j * c[j];
  return e;
}

std::vector<double> DraftOdds::drafts_made(uint32_t k) const {
  std::vector<double> c(k + 1, 0.0);
  double m = 1, pi = 1;  // the place's share made; the chance of making every draft up to it
  for (uint32_t i = 0; i < k; i++) {
    if (i < kOddsPlaces) m = place_made[i] + (1 - place_tried[i]) * m;
    c[i] = pi * (1 - m);
    pi *= m;
  }
  c[k] = pi;
  return c;
}

uint32_t choose_drafts(const DraftOdds &odds, uint32_t layer_drafts, uint32_t draft_max, uint32_t lookup_drafts,
                       uint32_t max_rows, const WindowTimes &times, double layer_tokens) {
  if (lookup_drafts < 2 || max_rows < 2 || times.ms(1) == 0) return 0;
  const double q = odds.lookup_accepted / (odds.lookup_accepted + odds.lookup_failed);
  const uint32_t k = std::min(layer_drafts, max_rows - 1);
  if (layer_tokens < 0) layer_tokens = 1.0 + std::min<double>(odds.layer_accepted, k);
  double best = layer_tokens / times.ms(k + 1);
  uint32_t take = 0;
  for (uint32_t cap : {draft_max, max_rows - 1}) {
    const uint32_t l = std::min({cap, lookup_drafts, max_rows - 1});
    double e = 0, ql = 1;
    for (uint32_t i = 0; i < l; i++) e += (ql *= q);
    const double r = (1.0 + e) / times.ms(l + 1);
    if (l >= 2 && r > best) best = r, take = l;
  }
  return take;
}

std::vector<uint32_t> even_drafts(uint32_t n, uint32_t k, uint32_t rows, uint32_t draft_max, uint32_t first) {
  std::vector<uint32_t> d(n, 0);
  const uint32_t spare = rows > n ? rows - n : 0;
  for (uint32_t i = 0; i < n; i++)
    d[i] = std::min({k, draft_max, spare / n + ((i + n - first % n) % n < spare % n ? 1u : 0u)});
  return d;
}

std::vector<uint32_t> split_drafts(const std::vector<DraftOdds> &slots, uint32_t k, uint32_t rows, uint32_t draft_max,
                                   const std::function<double(const std::vector<uint32_t> &)> &round_ms, uint32_t first,
                                   uint32_t *turns) {
  const uint32_t n = (uint32_t)slots.size();
  if (turns) *turns = 1;
  if (n == 0) return {};
  const uint32_t spare = rows > n ? rows - n : 0, base = std::min({k, draft_max, spare / n});
  const uint32_t more = std::min(k, draft_max) > base ? spare % n : 0;
  std::vector<uint32_t> d(n, base);
  if (more == 0) return d;
  // Each slot's tokens with base drafts, what one more adds, and whether that makes it faster.
  std::vector<double> tokens(n), gain(n);
  std::vector<bool> faster(n);
  const double t0 = round_ms(d);
  for (uint32_t i = 0; i < n; i++) {
    tokens[i] = 1.0 + slots[i].place_expected(base);
    gain[i] = 1.0 + slots[i].place_expected(base + 1) - tokens[i];
    d[i]++;
    faster[i] = gain[i] > 0 && (t0 <= 0 || (tokens[i] + gain[i]) / round_ms(d) > tokens[i] / t0);
    d[i]--;
  }
  // The slots it makes faster first, then by their tokens, fewest first.
  std::vector<uint32_t> order(n);
  for (uint32_t i = 0; i < n; i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (faster[a] != faster[b]) return (bool)faster[a];
    return tokens[a] < tokens[b];
  });
  // Next to each other in that order, a and b are close where one more draft would take a past b.
  auto close = [&](uint32_t a, uint32_t b) { return faster[a] && faster[b] && tokens[a] + gain[a] > tokens[b]; };
  uint32_t lo = more - 1, hi = more;
  if (!close(order[lo], order[hi])) {
    for (uint32_t j = 0; j < more; j++) d[order[j]]++;
    return d;
  }
  while (lo > 0 && close(order[lo - 1], order[lo])) lo--;
  while (hi + 1 < n && close(order[hi], order[hi + 1])) hi++;
  for (uint32_t j = 0; j < lo; j++) d[order[j]]++;
  std::vector<uint32_t> run(order.begin() + lo, order.begin() + hi + 1);
  std::sort(run.begin(), run.end());
  const uint32_t g = (uint32_t)run.size();
  for (uint32_t t = 0; t < more - lo; t++) d[run[(first + t) % g]]++;
  if (turns) *turns = g;
  return d;
}

SharedChoice choose_shared_drafts(const std::vector<DraftOdds> &slots, uint32_t draft_max, uint32_t max_rows,
                                  const RoundTimes &window, const WindowTimes &drafter, uint32_t first,
                                  const std::function<bool(const std::vector<uint32_t> &)> &fits, bool guard_skip) {
  const uint32_t n = (uint32_t)slots.size();
  SharedChoice c;
  if (n == 0) return c;
  auto width = [n](const std::vector<uint32_t> &d) {
    uint32_t w = n;
    for (uint32_t x : d) w += x;
    return w;
  };
  // A round's time: the window's, at the misses a row of the rounds lately, and the draft layer's pass after it, for
  // each width the round may have, by the chance of each slot's drafts made.
  auto ms = [&](const std::vector<uint32_t> &d) {
    std::vector<double> chance(1, 1.0);  // of each number of drafts made in all
    for (uint32_t i = 0; i < n; i++) {
      const std::vector<double> c = slots[i].drafts_made(d[i]);
      std::vector<double> next(chance.size() + d[i], 0.0);
      for (size_t a = 0; a < chance.size(); a++)
        for (size_t b = 0; b < c.size(); b++) next[a + b] += chance[a] * c[b];
      chance = std::move(next);
    }
    double t = 0;
    for (uint32_t x = 0; x < chance.size(); x++)
      if (chance[x] > 0) t += chance[x] * (window.ms(n + x) + drafter.ms(n + x));
    return t;
  };
  // A count k each of rows rows: the slots' tokens in all and the fewest a slot has, and the round's time; and its
  // split from slot first on (split). Where some slots get one draft more, each slot's tokens and the time are means
  // over the n slots that draft may start from, as the core moves that start each choice.
  auto price = [&](uint32_t k, uint32_t rows, double &total, double &low, std::vector<uint32_t> &split) {
    std::vector<double> tokens(n, 0.0);
    double t = 0;
    uint32_t starts = 1;
    for (uint32_t f = 0; f < starts; f++) {
      std::vector<uint32_t> d = split_drafts(slots, k, rows, draft_max, ms, f, f == 0 ? &starts : nullptr);
      for (uint32_t i = 0; i < n; i++) tokens[i] += 1.0 + slots[i].place_expected(d[i]);
      t += ms(d);
      if (f == first % starts) split = std::move(d);  // split_drafts gives the same from first as from first % starts
    }
    total = 0;
    for (uint32_t i = 0; i < n; i++) {
      total += tokens[i] / starts;
      low = i == 0 ? tokens[i] / starts : std::min(low, tokens[i] / starts);
    }
    return t / starts;
  };
  // The even split: of the counts the spare rows of kEvenRows allow, the one with the most tokens a millisecond, none
  // only once every slot's first draft is measured.
  const uint32_t even_rows = std::min(kEvenRows, max_rows), spare = even_rows > n ? even_rows - n : 0;
  const uint32_t most = std::min(draft_max, (spare + n - 1) / n);
  double even_tokens = 0, even_low = 0, even_ms = 0;
  if (window.seen() >= 2) {
    bool measured = true;
    for (const DraftOdds &o : slots) measured = measured && o.first_checks >= kFirstChecks;
    const bool may_skip = measured && (!guard_skip || window.timed(n));
    double best = -1;
    for (uint32_t k = may_skip ? 0 : std::min(1u, most); k <= most; k++) {
      double total = 0, low = 0;
      std::vector<uint32_t> d;
      double m = price(k, even_rows, total, low, d);
      // Skipping gives no fresh acceptance evidence until the next periodic check.
      if (guard_skip && k == 0) m = std::max(m, window.observed_ms(n) + drafter.ms(n));
      const double rate = total / m / (guard_skip && k == 0 ? 1.02 : 1.0);
      if (rate > best) best = rate, even_tokens = total, even_low = low, even_ms = m, c.even = std::move(d);
    }
    c.plain = measured && !may_skip && most > 0 && n / (window.ms(n) + drafter.ms(n)) > 1.02 * best;
  } else {
    c.even = split_drafts(slots, std::min(kSharedDrafts, most), even_rows, draft_max, ms, first);
  }
  // A probability stop can make the only measured width smaller than the split we requested.
  // Offer both directions so repeated stops at the same depth cannot trap the trial.
  if (window.seen() < 2) {
    if (guard_skip && !window.seen()) return c;
    auto candidate = [&](uint32_t k, uint32_t rows) {
      auto d = split_drafts(slots, k, rows, draft_max, ms, first);
      if (width(d) == width(c.even) || window.timed(width(d)) || (fits && !fits(d))) d.clear();
      return d;
    };
    c.wide = candidate(kSharedDrafts + 1, max_rows);
    if (window.seen()) {
      if (most > 1) c.narrow = candidate(1, even_rows);
    } else if (width(c.wide) <= kEvenRows) {
      c.wide.clear();
    }
    return c;
  }
  if (max_rows <= kEvenRows) return c;
  // A count of the whole step's rows that gives more tokens a millisecond in total, and its slowest slot no fewer
  // than the even split's slowest (ahead); else, for the trial's checks, the one with the most tokens a millisecond.
  double best_rate = 0;
  for (uint32_t k = 1; k <= draft_max; k++) {
    if (width(even_drafts(n, k, max_rows, draft_max)) <= kEvenRows) continue;
    double t = 0, low = 0;
    std::vector<uint32_t> d;
    const double m = price(k, max_rows, t, low, d);
    const bool ahead = low / m >= even_low / even_ms && t / m > even_tokens / even_ms;
    const bool better = c.wide.empty() || (ahead != c.wide_ahead ? ahead : t / m > best_rate);
    if (better && (!fits || fits(d))) {
      best_rate = t / m, c.wide_ahead = ahead, c.wide_tokens = t, c.wide_ms = m;
      c.wide = std::move(d);
    }
  }
  if (!c.wide.empty()) c.even_tokens = even_tokens, c.even_ms = even_ms;
  return c;
}

void SingleDrafts::add(uint32_t verified, uint32_t accepted, uint32_t emitted) {
  // The last emitted pick counts, but the target may have scored more rows after a stop token.
  const uint32_t checked = std::min({verified, accepted + 1, emitted});
  if (checked) recent_[checks_++ % kSharedCheck] = {checked, std::min(accepted, checked)};
}

double SingleDrafts::agreement() const {
  // Two matches and a miss keep the first few observations from determining the whole estimate.
  double matched = 2, checked = 3;
  for (const auto &r : recent_) {
    matched += r.matched;
    checked += r.checked;
  }
  return matched / checked;
}

bool SingleDrafts::may_cut(uint32_t n, const RoundTimes &window, double block_ms) const {
  return n > 2 && n < STEP_MAX_RUN && checks_ >= kFirstChecks && (checks_ + 1) % kSharedCheck != 0 &&
         window.timed(n + 1) && block_ms > 0;
}

SingleDrafts::Prefix SingleDrafts::best(std::span<const double> proposal, const RoundTimes &window,
                                        double block_ms) const {
  const uint32_t n = (uint32_t)proposal.size();
  Prefix full{n, 1};
  double chance = 1;
  for (const double p : proposal) full.tokens += (chance *= p);
  if (!may_cut(n, window, block_ms)) return full;
  Prefix take = full, cut;
  double rate = 1.02 * full.tokens / (window.ms(n + 1) + block_ms);
  chance = 1;
  while (cut.drafts + 1 < n) {
    cut.tokens += (chance *= proposal[cut.drafts++]);
    if (cut.drafts < 2 || chance * proposal[cut.drafts] > kTailRisk || !window.timed(cut.drafts + 1)) continue;
    const double r = cut.tokens / (window.ms(cut.drafts + 1) + block_ms);
    if (r > rate || (r == rate && take.drafts < n)) rate = r, take = cut;
  }
  return take;
}

uint32_t SingleDrafts::choose(std::span<const double> proposal, const RoundTimes &window, double block_ms) {
  const uint32_t n = (uint32_t)proposal.size(), take = best(proposal, window, block_ms).drafts;
  if (!may_cut(n, window, block_ms) || checks_ < next_probe_) return take;
  bool cold = true;
  for (uint32_t k = 2; k < n; k++) cold = cold && !window.timed(k + 1);
  // The width to try: one with a single timing, else the shortest with none, else the one timed longest ago.
  uint32_t probe = n;
  auto rank = [&](uint32_t k) { return window.unsettled(k + 1) ? 0 : window.timed(k + 1) ? 2 : 1; };
  double chance = proposal[0] * proposal[1];
  for (uint32_t k = 2; k < n; k++) {
    chance *= proposal[k];  // of losing the first omitted draft
    const bool second = window.unsettled(k + 1) && probes_ % 2;
    const uint32_t wait = window.timed(k + 1) ? 4 * kTrialCheck : kTrialCheck;
    if (k == take || chance > kTailRisk || !(cold || second || window.age(k + 1) >= wait)) continue;
    if (probe == n || rank(k) < rank(probe) ||
        (rank(k) == 2 && rank(probe) == 2 && window.age(k + 1) > window.age(probe + 1)))
      probe = k;
  }
  if (probe == n) return take;
  // Charge the attempt now. Two attempts normally finish a timing; back off if they did not.
  probes_ = window.timed(probe + 1) ? 0 : probes_ + 1;
  next_probe_ = checks_ + (probes_ % 2 ? 1 : 4 * kSharedCheck - 1);
  return probe;
}

std::vector<uint32_t> window_drafts(const std::vector<uint32_t> &made, uint32_t rows, uint32_t first) {
  const uint32_t n = (uint32_t)made.size();
  std::vector<uint32_t> d(n, 0);
  uint32_t left = rows > n ? rows - n : 0;
  for (bool more = true; more && left > 0;) {
    more = false;
    for (uint32_t t = 0; t < n && left > 0; t++) {
      const uint32_t i = (first + t) % n;
      if (d[i] < made[i]) d[i]++, left--, more = true;
    }
  }
  return d;
}

std::vector<uint32_t> RoundTrial::warmup(const SharedChoice &c) {
  if (c.wide.empty() && c.narrow.empty()) return c.even;
  const uint32_t pick = ++cold_picks_;
  if (pick > kColdProbes && pick % kTrialCheck) return c.even;
  // Give each split two chances to supply the two samples needed for a measured width.
  const uint32_t attempt = pick <= kColdProbes ? pick - 1 : kColdProbes + pick / kTrialCheck - 1;
  if (c.wide.empty() || (!c.narrow.empty() && (attempt / 2) % 2)) return c.narrow;
  return c.wide;
}

bool RoundTrial::plain(const SharedChoice &c) {
  return c.plain && (++plain_picks_ <= 2 || plain_picks_ % kTrialCheck == 0);
}

bool RoundTrial::wide(const SharedChoice &c) {
  cold_picks_ = 0;
  picks_++;
  const bool faster =
      c.wide_ahead && c.wide_tokens / c.wide_ms * correction(true) > c.even_tokens / c.even_ms * correction(false);
  const uint32_t check = rounds_[!faster] < kTrialRounds ? kTrialCheck / 2 : kTrialCheck;
  return picks_ % check == 0 ? !faster : faster;
}

void RoundTrial::add_round(bool wide, double tokens, double ms, double est_tokens, double est_ms) {
  if (est_tokens <= 0 || est_ms <= 0) return;
  if (rounds_[wide] == 0) {
    tokens_[wide] = kTrialPriorRounds * kTrialPrior[wide] * est_tokens, ms_[wide] = kTrialPriorRounds * est_ms;
    est_tokens_[wide] = kTrialPriorRounds * est_tokens, est_ms_[wide] = kTrialPriorRounds * est_ms;
  }
  const double keep = 1 - kTrialDecay;
  tokens_[wide] = tokens_[wide] * keep + tokens, ms_[wide] = ms_[wide] * keep + ms;
  est_tokens_[wide] = est_tokens_[wide] * keep + est_tokens, est_ms_[wide] = est_ms_[wide] * keep + est_ms;
  rounds_[wide]++;
}

void RoundTrial::add_time(bool wide, double ms) {
  if (rounds_[wide] > 0) ms_[wide] += ms;
}

double RoundTrial::correction(bool wide) const {
  if (ms_[wide] <= 0 || est_ms_[wide] <= 0 || est_tokens_[wide] <= 0) return kTrialPrior[wide];
  return (tokens_[wide] / ms_[wide]) / (est_tokens_[wide] / est_ms_[wide]);
}

int trial_arm(const TrialPick &pick, const std::vector<uint64_t> &choices) {
  if (pick.arm < 0 || pick.choice == 0 || choices.size() != pick.slots) return -1;
  for (const uint64_t c : choices)
    if (c != pick.choice) return -1;
  return pick.arm;
}

}  // namespace engine
