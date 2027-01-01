// Level 1 (docs/TESTING.md): drafts from a slot's own tokens and the choice between them and the draft layer's, and
// the drafts of several slots (api/lookup.h), on made-up histories and times. No card.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "api/lookup.h"
#include "test_util.h"

using engine::choose_drafts;
using engine::choose_shared_drafts;
using engine::DraftOdds;
using engine::even_drafts;
using engine::Lookup;
using engine::RoundTimes;
using engine::SharedChoice;
using engine::split_drafts;
using engine::WindowTimes;

namespace {

bool never(int32_t) { return false; }
bool is_99(int32_t t) { return t == 99; }

// n distinct tokens from first.
std::vector<int32_t> run(int32_t first, uint32_t n) {
  std::vector<int32_t> v;
  for (uint32_t i = 0; i < n; i++) v.push_back(first + (int32_t)i);
  return v;
}

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// n slots whose draft layer's drafts are accepted, accepted of offered a round.
std::vector<DraftOdds> slots(uint32_t n, uint32_t accepted, uint32_t offered) {
  DraftOdds o;
  for (int i = 0; i < 200; i++) o.layer_round(accepted, offered);
  return std::vector<DraftOdds>(n, o);
}

std::vector<uint32_t> v(std::initializer_list<uint32_t> l) { return l; }

// n slots whose draft layer's drafts are accepted at each place as p gives, and made as m gives (all where m is
// empty), the places past them as their last, measured.
std::vector<DraftOdds> placed(uint32_t n, std::initializer_list<double> p, std::initializer_list<double> m = {}) {
  DraftOdds o;
  o.layer_accepted = *p.begin(), o.layer_offered = 1, o.first_checks = engine::kFirstChecks;
  uint32_t i = 0;
  for (double x : p) o.place_accepted[i] = x, o.place_checked[i] = 1, i++;
  i = 0;
  for (double x : m) o.place_made[i] = x, o.place_tried[i] = 1, i++;
  return std::vector<DraftOdds>(n, o);
}

}  // namespace

int main() {
  // A run of 30 tokens, other tokens, then the run's first 20 again: the lookup proposes what followed them.
  {
    const std::vector<int32_t> t = cat(cat(run(100, 30), run(500, 10)), run(100, 19));
    Lookup lk;
    const std::vector<int32_t> d = lk.drafts(t, 119, 7, never);
    EXPECT(d == run(120, 7), "repeat: %zu drafts, first %d", d.size(), d.empty() ? -1 : d[0]);
    EXPECT(lk.drafts(t, 119, 3, never) == run(120, 3), "cap 3");
    EXPECT(lk.drafts(t, 7, 7, never).empty(), "no match for another next");
    // Indexed ahead a piece at a time, as a prompt is read: the same drafts.
    Lookup ahead;
    ahead.index(std::vector<int32_t>(t.begin(), t.begin() + 25));
    ahead.index(t);
    EXPECT(ahead.drafts(t, 119, 7, never) == run(120, 7), "indexed ahead");
  }

  {
    const auto full = run(81, 19), prefix = run(81, 11);
    const auto twice = cat(full, full);
    const auto t = cat(twice, prefix);
    EXPECT(Lookup{}.drafts(t, 92, 7, never, true) == run(93, 7), "two agreeing matches");
    EXPECT(Lookup{}.drafts(cat(full, prefix), 92, 7, never, true).empty(), "one match");
    EXPECT(Lookup{}.drafts(t, 92, 7, is_99, true).empty(), "media cuts the proposal short");
    EXPECT(Lookup{}.drafts(std::vector<int32_t>(24, 1), 1, 7, never, true).empty(), "short overlapping matches");
    auto other = full;
    other.back() = 0;
    const auto conflict = cat(other, t);
    Lookup lk;
    EXPECT(lk.drafts(conflict, 92, 7, never, true).empty(), "third match differs at the last token");
    EXPECT(lk.drafts(conflict, 92, 7, never) == run(93, 7), "ordinary lookup still breaks ties by recency");
  }

  // A match shorter than kLookupMin proposes nothing; one of kLookupMin does.
  {
    const uint32_t m = engine::kLookupMin;
    std::vector<int32_t> t = cat(cat(run(100, 30), run(500, 10)), run(100, m - 2));
    Lookup lk;
    EXPECT(lk.drafts(t, 100 + (int32_t)m - 2, 7, never).empty(), "match of %u", m - 1);
    t.push_back(100 + (int32_t)m - 2);  // the history grows by one: the index follows it
    EXPECT(lk.drafts(t, 100 + (int32_t)m - 1, 7, never) == run(100 + (int32_t)m, 7), "match of %u", m);
  }

  // The drafts end before the first token stop holds for, and at next's position.
  {
    std::vector<int32_t> t = cat(run(100, 20), {99, 1, 2});
    t = cat(cat(t, run(500, 10)), run(100, 19));
    Lookup lk;
    EXPECT(lk.drafts(t, 119, 7, is_99).empty(), "stop at once");
    EXPECT(lk.drafts(t, 119, 7, never) == std::vector<int32_t>({99, 1, 2, 500, 501, 502, 503}), "no stop");
    // A stop that holds state, as the C ABI's code passes for the model's image tokens.
    const int32_t at = 2;
    EXPECT(lk.drafts(t, 119, 7, [&at](int32_t x) { return x == at; }) == std::vector<int32_t>({99, 1}),
           "a lambda's stop");
    // The run's start right after itself: the drafts run up to next and stop there.
    const std::vector<int32_t> u = cat(run(100, 20), run(100, 19));
    Lookup lu;
    const std::vector<int32_t> du = lu.drafts(u, 119, 7, never);
    EXPECT(du == std::vector<int32_t>({100, 101, 102, 103, 104, 105, 106}), "adjacent: %zu", du.size());
  }

  // Of two matches the longer wins, and of two as long the newer.
  {
    // A: 20 tokens then 1; B: the same 20 then 2; then the 20 again. Both match 20 (capped at 64 by neither): newer.
    std::vector<int32_t> t = cat(cat(run(100, 20), {1}), run(700, 5));
    t = cat(cat(cat(t, run(100, 20)), {2}), run(800, 5));
    t = cat(t, run(100, 19));
    Lookup lk;
    EXPECT(lk.drafts(t, 119, 1, never) == std::vector<int32_t>({2}), "newer of two");
    // A longer match further back wins: the history before the last copy agrees with the first copy only.
    std::vector<int32_t> v = cat(cat(cat(run(300, 10), run(100, 20)), {1}), run(700, 5));
    v = cat(cat(cat(v, run(100, 20)), {2}), run(800, 5));
    v = cat(cat(v, run(300, 10)), run(100, 19));
    Lookup lv;
    EXPECT(lv.drafts(v, 119, 1, never) == std::vector<int32_t>({1}), "longer of two");
  }

  // A window's time: seen widths, a line between them, and past the widest the line through the two widest.
  {
    WindowTimes w;
    EXPECT(w.ms(4) == 0, "nothing seen");
    w.add(1, 16.0);
    w.add(4, 26.0);
    EXPECT(w.ms(1) == 16.0 && w.ms(4) == 26.0, "seen");
    EXPECT(w.ms(2) > 19.3 && w.ms(2) < 19.4, "between: %g", w.ms(2));
    EXPECT(w.ms(8) > 39.3 && w.ms(8) < 39.4, "past, on the line through 1 and 4: %g", w.ms(8));
    w.add(8, 64.0);
    EXPECT(w.ms(8) == 64.0 && w.ms(6) == 45.0, "after 8: %g %g", w.ms(8), w.ms(6));
    // The second time replaces the first (a list's first run), and later ones join a running mean.
    w.add(8, 48.0);
    EXPECT(w.ms(8) == 48.0, "second: %g", w.ms(8));
    w.add(8, 64.0);
    EXPECT(w.ms(8) == 49.0, "mean: %g", w.ms(8));
    // With one width seen: below it, its time; past it, in proportion to the rows.
    WindowTimes one;
    one.add(4, 26.0);
    EXPECT(one.ms(2) == 26.0 && one.ms(8) == 52.0, "one width: %g %g", one.ms(2), one.ms(8));
    // Below the narrowest seen: on the line through the two narrowest, no dearer than the narrowest and no less than
    // in proportion to the rows.
    WindowTimes line = one, dearer = one, steep = one;
    line.add(6, 30.0);
    EXPECT(line.ms(2) == 22.0 && line.ms(1) == 20.0, "below, on the line: %g %g", line.ms(2), line.ms(1));
    dearer.add(6, 20.0);
    EXPECT(dearer.ms(2) == 26.0, "below, a narrower width dearer: %g", dearer.ms(2));
    steep.add(8, 64.0);
    EXPECT(steep.ms(2) == 13.0, "below, in proportion: %g", steep.ms(2));
    // Past the widest seen: from the widest at the gentler slope of the line through the two widest and the line
    // through the narrowest and the widest. 2, 8 and 10 rows at 20, 32 and 44 ms: 6 ms a row against 3, so 16 rows
    // are 62 ms, not 80. At 20, 38 and 40 ms: 1 ms a row against 2.5, so 46 ms.
    WindowTimes slow_widest, flat_widest;
    slow_widest.add(2, 20.0), slow_widest.add(8, 32.0), slow_widest.add(10, 44.0);
    flat_widest.add(2, 20.0), flat_widest.add(8, 38.0), flat_widest.add(10, 40.0);
    EXPECT(slow_widest.ms(16) == 62.0 && flat_widest.ms(16) == 46.0, "past, gentler: %g %g", slow_widest.ms(16),
           flat_widest.ms(16));
  }

  {
    WindowTimes times;
    DraftOdds odds;
    EXPECT(!engine::full_lookup_always_wins(odds, times), "no window times");
    times.add(1, 16);
    times.add(3, 24);
    times.add(8, 32);
    EXPECT(engine::full_lookup_always_wins(odds, times), "lookup beats every proposal length");
    auto slow = times;
    slow.add(8, 64);
    EXPECT(choose_drafts(odds, 7, 7, 7, 8, slow) == 7 && choose_drafts(odds, 2, 7, 7, 8, slow) == 0,
           "a short DFlash proposal should beat the expensive lookup");
    EXPECT(!engine::full_lookup_always_wins(odds, slow), "ignored the shorter window");
    for (int i = 0; i < 4; i++) odds.lookup_round(0, 7);
    EXPECT(!engine::full_lookup_always_wins(odds, times), "ignored lookup failures");
  }

  // A round of several slots' time: each width's time less its misses at one cost a miss.
  {
    RoundTimes r;
    EXPECT(r.net(4) == 0 && r.seen() == 0, "nothing seen");
    // A width's first round is not trusted: one round leaves it unseen, and the second replaces it.
    r.add(4, 90.0, 0);
    EXPECT(r.seen() == 0, "one round: %u", r.seen());
    r.add(4, 24.0, 0);
    EXPECT(r.seen() == 1 && std::fabs(r.net(4) - 24.0) < 1e-9, "second: %g", r.net(4));
    // One width seen: priced as WindowTimes prices it, its time below it and in proportion past it.
    EXPECT(std::fabs(r.net(2) - 24) < 1e-9 && std::fabs(r.net(8) - 48) < 1e-9, "one width: %g %g", r.net(2), r.net(8));
    // Below the narrowest seen, the line through 4 and 8 rows falls under the time in proportion to the rows.
    r.add(8, 80.0, 0), r.add(8, 80.0, 0);
    EXPECT(std::fabs(r.net(3) - 18) < 1e-9 && std::fabs(r.net(2) - 12) < 1e-9, "proportion: %g %g", r.net(3),
           r.net(2));
    // Widths 4, 6 and 8 cost 24, 28 and 32 ms, each miss 0.025 ms more, with misses that vary round to round.
    RoundTimes t;
    const double base[] = {0, 0, 0, 0, 24, 0, 28, 0, 32};
    for (int i = 0; i < 200; i++)
      for (uint32_t w : {4u, 6u, 8u}) {
        const uint32_t misses = (uint32_t)(w * (10 + (i * 37 + w * 11) % 90));
        t.add(w, base[w] + 0.025 * misses, misses);
      }
    EXPECT(std::fabs(t.miss_ms() - 0.025) < 1e-6, "cost a miss: %g", t.miss_ms());
    EXPECT(std::fabs(t.net(4) - 24) < 1e-3 && std::fabs(t.net(6) - 28) < 1e-3 && std::fabs(t.net(8) - 32) < 1e-3,
           "net: %g %g %g", t.net(4), t.net(6), t.net(8));
    // Between seen widths a line; past the widest, and below the narrowest, the line through the two widest or
    // narrowest.
    EXPECT(std::fabs(t.net(5) - 26) < 1e-3 && std::fabs(t.net(12) - 40) < 1e-3 && std::fabs(t.net(2) - 20) < 1e-3,
           "unseen: %g %g %g", t.net(5), t.net(12), t.net(2));
    EXPECT(std::fabs(t.net(1) - 18) < 1e-3, "one row: %g", t.net(1));
    // A width dearer than a wider one is priced as the wider.
    for (int i = 0; i < 2; i++) t.add(5, 40.0, 0);
    EXPECT(std::fabs(t.net(5) - 28) < 1e-3, "5 above 6: %g", t.net(5));
    // A window's time: its net time and its rows at the misses a row lately, which the first round sets.
    RoundTimes u;
    u.add(4, 30.0, 400);
    EXPECT(u.misses_row() == 100 && u.ms(4) == 0, "first round: %g %g", u.misses_row(), u.ms(4));
    for (int i = 0; i < 40; i++)
      for (uint32_t w : {4u, 8u}) {
        const uint32_t misses = w * (i % 2 ? 100 : 200);
        u.add(w, base[w] + 0.025 * misses, misses);
      }
    EXPECT(u.misses_row() > 100 && u.misses_row() < 200, "misses a row: %g", u.misses_row());
    EXPECT(std::fabs(u.ms(8) - (32 + 0.025 * u.misses_row() * 8)) < 1e-3, "with misses: %g", u.ms(8));
  }

  // A solo width loses its old price only after repeated fast rounds with comparable work.
  {
    RoundTimes solo, shared;
    for (int i = 0; i < 16; ++i) {
      solo.add_solo(8, 64, 128);
      shared.add(8, 64, 128);
    }
    auto light = solo;
    auto slow = shared;
    for (int i = 0; i < 8; ++i) {
      light.add_solo(8, 24, 32);
      slow.add(8, 24, 32);
    }
    EXPECT(std::fabs(light.observed_ms(8) - slow.observed_ms(8)) < 1e-9,
           "cheap rounds with fewer misses discarded the old price");

    solo.add_solo(8, 28, 128);
    EXPECT(solo.observed_ms(8) > 28, "one fast round discarded the old price");
    solo.add_solo(8, 64, 128);
    solo.add_solo(8, 28, 128);
    EXPECT(solo.observed_ms(8) > 28, "fast rounds separated by a slow round confirmed a drop");
    solo.add_solo(4, 16, 64);
    solo.add_solo(4, 16, 64);
    solo.add_solo(8, 24, 128);
    EXPECT(solo.timed(8) && std::fabs(solo.observed_ms(8) - 24) < 1e-9 && std::fabs(solo.ms(8) - 24) < 1e-9,
           "repeatable drop did not reset the solo price: %g", solo.observed_ms(8));
    EXPECT(solo.timed(4) && std::fabs(solo.observed_ms(4) - 16) < 1e-9, "reset changed another width's price");

    shared.add(8, 28, 128);
    shared.add(8, 24, 128);
    EXPECT(shared.observed_ms(8) > 28, "two fast rounds discarded the shared price");
  }

  // The cost a miss from few rounds with nearly the same misses. The first 30 rounds and steps of several slots of
  // three requests on prose on two cards, as traced: the 8th and 10th rounds of 7 rows had 503 and 505 CPU experts
  // and took 38.5 and 45.5 ms, which fitted 3.50 ms a miss and priced 3 rows at 893 ms and 8 at 2,381; the 22nd, of
  // 7 rows, took 135.1 ms. A measured cost is about 0.026 ms. Priced in proportion to the rows, 8 rows cost 2.67
  // times 3 rows; measured, 8 rows took 1.6 times 3 rows.
  {
    static const struct {
      uint32_t rows, misses;
      double ms;
    } traced[] = {{2, 173, 45.1}, {8, 514, 49.8}, {3, 140, 29.0}, {3, 234, 29.4}, {6, 747, 50.5},
                  {7, 832, 49.6}, {10, 849, 93.4}, {7, 503, 38.5}, {10, 916, 55.1}, {7, 505, 45.5},
                  {8, 570, 43.1}, {3, 213, 28.8}, {3, 171, 25.4}, {7, 534, 40.6}, {7, 465, 40.9},
                  {7, 657, 45.8}, {4, 331, 33.5}, {8, 701, 47.9}, {8, 627, 65.6}, {6, 434, 45.0},
                  {9, 809, 63.4}, {7, 692, 135.1}, {7, 508, 70.2}, {3, 243, 39.3}, {3, 248, 32.0},
                  {3, 258, 31.2}, {7, 738, 50.8}, {3, 310, 32.5}, {3, 367, 33.6}, {3, 289, 31.1}};
    RoundTimes r;
    for (int i = 0; i < 30; i++) {
      r.add(traced[i].rows, traced[i].ms, traced[i].misses);
      if (i == 9 || i == 29)
        EXPECT(r.miss_ms() < 0.1 && r.ms(8) < 2 * r.ms(3) && r.ms(3) > 20 && r.ms(3) < 40,
               "after %d: cost %g, 3 rows %g, 8 rows %g", i + 1, r.miss_ms(), r.ms(3), r.ms(8));
    }
  }

  // The choice, with times like the cards' (1 row 16 ms, 4 rows 26, 8 rows 64).
  {
    WindowTimes w;
    w.add(1, 16.0);
    w.add(2, 19.3);
    w.add(3, 22.8);
    w.add(4, 26.0);
    w.add(8, 64.0);
    DraftOdds odds;  // the lookup's acceptance 0.9 to start with, the draft layer's 2 a round
    EXPECT(choose_drafts(odds, 3, 3, 1, 8, w) == 0, "one lookup draft: the draft layer");
    // 3 lookup drafts at 0.9 make 3.44 tokens in 26 ms, against the draft layer's 3 in 26.
    EXPECT(choose_drafts(odds, 3, 3, 7, 8, w) == 3, "high acceptance: %u", choose_drafts(odds, 3, 3, 7, 8, w));
    // With every lookup draft accepted lately, 7 at once (8 tokens in 64 ms) still loses to 3 (4 in 26).
    DraftOdds sure;
    for (int i = 0; i < 50; i++) sure.lookup_round(7, 7);
    EXPECT(choose_drafts(sure, 3, 3, 7, 8, w) == 3, "sure: 3");
    // When the 8-row window is cheap, the lookup takes it.
    WindowTimes fast = w;
    for (int i = 0; i < 100; i++) fast.add(8, 30.0);
    EXPECT(choose_drafts(sure, 3, 3, 7, 8, fast) == 7, "cheap 8 rows: %u", choose_drafts(sure, 3, 3, 7, 8, fast));
    // A lookup that keeps failing gives way to the draft layer.
    DraftOdds bad;
    for (int i = 0; i < 20; i++) bad.lookup_round(0, 3);
    EXPECT(choose_drafts(bad, 3, 3, 7, 8, w) == 0, "failing lookup");
    // Without the draft layer's drafts (all below its probability) the choice is against one row alone.
    EXPECT(choose_drafts(odds, 0, 3, 7, 8, w) == 3, "no layer drafts");
    // Nothing timed yet: no lookup.
    EXPECT(choose_drafts(sure, 3, 3, 7, 8, WindowTimes{}) == 0, "no times");
    fast.freeze();
    w.freeze();
    fast.add(8, 0.01);
    w.add(8, 1000);
    EXPECT(choose_drafts(sure, 3, 3, 7, 8, w) == 7, "fixed costs still allow a longer lookup");
    EXPECT(fast.ms(8) == w.ms(8) && fast.ms(8) > fast.ms(4), "fixed costs ignore timings before and after");
  }

  // The draft layer's acceptance a draft: accepted over checked, to the powers 1 to k. A round of 4 that accepts 1
  // checked 2.
  {
    DraftOdds o;
    for (int i = 0; i < 200; i++) o.layer_round(1, 4);  // 0.5 a draft
    EXPECT(o.layer_expected(0) == 0, "k 0");
    EXPECT(std::fabs(o.layer_expected(1) - 0.5) < 1e-6 && std::fabs(o.layer_expected(3) - 0.875) < 1e-6, "k 1, 3: %g %g",
           o.layer_expected(1), o.layer_expected(3));
    DraftOdds none;
    for (int i = 0; i < 200; i++) none.layer_round(0, 3);
    EXPECT(none.layer_expected(3) < 1e-6, "never accepted: %g", none.layer_expected(3));
    // Each place's own: the first always accepted, the second never; places no round reaches start from the place
    // before.
    EXPECT(std::fabs(o.place_expected(3) - 1) < 1e-6, "places: %g", o.place_expected(3));
    DraftOdds sure;
    for (int i = 0; i < 200; i++) sure.layer_round(3, 3);
    EXPECT(std::fabs(sure.place_expected(7) - 7) < 1e-6, "past the places reached: %g", sure.place_expected(7));
    // A round asked for 3 that made 1, accepted: the second place is never made, so a round of 3 makes 1 draft and
    // accepts it; the acceptance a draft does not see the drafts not made.
    DraftOdds short_made;
    for (int i = 0; i < 200; i++) short_made.layer_round(1, 1, 3);
    EXPECT(std::fabs(short_made.place_expected(3) - 1) < 1e-6 && std::fabs(short_made.place_drafts(3) - 1) < 1e-6 &&
               std::fabs(short_made.layer_expected(3) - 3) < 1e-6,
           "asked, not made: %g %g %g", short_made.place_expected(3), short_made.place_drafts(3),
           short_made.layer_expected(3));
    // Asked for 2, every draft made and accepted in half the rounds and only the first in the others: 1.5 drafts
    // made and accepted.
    DraftOdds half_made;
    for (int i = 0; i < 200; i++) half_made.layer_round(1 + i % 2, 1 + i % 2, 2);
    EXPECT(std::fabs(half_made.place_expected(2) - 1.5) < 0.05 && std::fabs(half_made.place_drafts(2) - 1.5) < 0.05,
           "half made: %g %g", half_made.place_expected(2), half_made.place_drafts(2));
    // Asked for 2 and made none: nothing made or accepted, the acceptance a draft as it was, the first place tried.
    DraftOdds none_made;
    for (int i = 0; i < 200; i++) none_made.layer_round(0, 0, 2);
    EXPECT(none_made.place_expected(2) < 1e-6 && none_made.place_drafts(2) < 1e-6 &&
               std::fabs(none_made.layer_expected(1) - 2.0 / 3) < 1e-6 && none_made.first_checks == 200,
           "none made: %g %g %g %u", none_made.place_expected(2), none_made.place_drafts(2),
           none_made.layer_expected(1), none_made.first_checks);
    // No round says what it asked for: every draft asked for is made.
    EXPECT(std::fabs(sure.place_drafts(5) - 5) < 1e-6, "made, not asked: %g", sure.place_drafts(5));
    // A place few rounds reach keeps what they gave: the second place rejected in 50 rounds, then 200 of one draft.
    DraftOdds kept;
    for (int i = 0; i < 50; i++) kept.layer_round(1, 2);
    for (int i = 0; i < 200; i++) kept.layer_round(1, 1);
    EXPECT(kept.place_expected(2) < 1.01, "kept: %g", kept.place_expected(2));
  }

  // The drafts of several slots shared out of a step's rows: the rows past one a slot, at most k and draft_max each.
  {
    EXPECT(even_drafts(3, 7, 16, 7) == v({5, 4, 4}), "3 of 16");
    EXPECT(even_drafts(3, 2, 8, 7) == v({2, 2, 1}), "3 of 8, 2 at most");
    EXPECT(even_drafts(2, 7, 8, 3) == v({3, 3}), "draft_max 3");
    EXPECT(even_drafts(8, 2, 8, 7) == std::vector<uint32_t>(8, 0), "8 of 8");
    EXPECT(even_drafts(9, 2, 8, 7) == std::vector<uint32_t>(9, 0), "more slots than rows");
    // The one draft more from slot first on, past the last from the first.
    EXPECT(even_drafts(3, 2, 8, 7, 1) == v({1, 2, 2}), "3 of 8 from the second");
    EXPECT(even_drafts(3, 2, 8, 7, 2) == v({2, 1, 2}), "3 of 8 from the third");
    EXPECT(even_drafts(3, 7, 16, 7, 2) == v({4, 4, 5}), "3 of 16 from the third");
    EXPECT(even_drafts(3, 7, 16, 7, 4) == v({4, 5, 4}), "first past the slots");
  }

  // The one draft more by the slots' tokens: first to the slots it makes faster, of them to the fewest, close slots
  // in turns. A round here takes 30 ms and 1 a row.
  {
    auto ms = [](const std::vector<uint32_t> &d) {
      double r = (double)d.size();
      for (uint32_t x : d) r += x;
      return 30 + r;
    };
    // Slots alike are all close: the drafts go as even_drafts gives them, from first on.
    for (uint32_t f = 0; f < 4; f++) {
      uint32_t turns = 0;
      EXPECT(split_drafts(slots(3, 3, 3), 2, 8, 7, ms, f, &turns) == even_drafts(3, 2, 8, 7, f) && turns == 3,
             "alike, from %u: %u turns", f, turns);
    }
    // 1 each of 8 rows: 1.9, 1.6 and 1.3 tokens in 36 ms. One more makes each faster: the slot at 1.3 takes one; the
    // second would take the slot at 1.6 to 1.96, past the one at 1.9, so those two take it in turns.
    const DraftOdds hi = placed(1, {0.9})[0], mid = placed(1, {0.6})[0], lo = placed(1, {0.3})[0];
    uint32_t turns = 0;
    EXPECT(split_drafts({hi, mid, lo}, 2, 8, 7, ms, 0, &turns) == v({2, 1, 2}) && turns == 2, "close: %u", turns);
    EXPECT(split_drafts({hi, mid, lo}, 2, 8, 7, ms, 1) == v({1, 2, 2}), "close, the next turn");
    EXPECT(split_drafts({hi, mid, lo}, 2, 8, 7, ms, 2) == v({2, 1, 2}), "close, past the run");
    // 4 each of 16 rows: 4.10, 2.31 and 1.43 tokens in 45 ms. A fifth draft adds 0.002 to the slot at 0.3, slower
    // in the round of 46 ms, so the slot at 2.31 takes it, short of the next.
    EXPECT(split_drafts({hi, mid, lo}, 7, 16, 7, ms, 0, &turns) == v({4, 5, 4}) && turns == 1, "fewest: %u", turns);
    EXPECT(split_drafts({lo, hi, mid}, 7, 16, 7, ms, 1) == v({4, 4, 5}), "fewest, another order");
    // With no time, every slot one more adds to is made faster: the slot at 0.3 takes it.
    auto none_timed = [](const std::vector<uint32_t> &) { return 0.0; };
    EXPECT(split_drafts({hi, mid, lo}, 7, 16, 7, none_timed) == v({4, 4, 5}), "no time");
    // Slots copying text at 0.97, 0.98 and 0.99 a draft are within a draft of each other: all take turns.
    const std::vector<DraftOdds> copy = {placed(1, {0.97})[0], placed(1, {0.98})[0], placed(1, {0.99})[0]};
    EXPECT(split_drafts(copy, 7, 16, 7, ms, 0, &turns) == v({5, 4, 4}) && turns == 3, "copy: %u turns", turns);
    EXPECT(split_drafts(copy, 7, 16, 7, ms, 2) == v({4, 4, 5}), "copy, third turn");
    // A slot that accepts none is not made faster: the two that accept every draft take the drafts.
    const DraftOdds sure = slots(1, 3, 3)[0], none = slots(1, 0, 3)[0];
    for (uint32_t f = 0; f < 3; f++) {
      EXPECT(split_drafts({sure, sure, none}, 2, 8, 7, ms, f) == v({2, 2, 1}), "none last, from %u", f);
      EXPECT(split_drafts({none, sure, sure}, 2, 8, 7, ms, f) == v({1, 2, 2}), "none first, from %u", f);
    }
    // No one more: k at most spare / n, or no spare rows.
    EXPECT(split_drafts({hi, mid, lo}, 1, 8, 7, ms, 0, &turns) == v({1, 1, 1}) && turns == 1, "k 1");
    EXPECT(split_drafts({hi, mid, lo}, 7, 3, 7, ms) == v({0, 0, 0}), "no spare rows");
    EXPECT(split_drafts({}, 7, 16, 7, ms).empty(), "no slots");
  }

  // The same costs and history need not give the same choice for different proposals.
  {
    RoundTimes w, flat, close, one_width, empty_width;
    for (int i = 0; i < 2; i++) {
      w.add(8, 30, 0);
      w.add(5, 20, 0);
      flat.add(8, 20, 0);
      flat.add(5, 20, 0);
      close.add(8, 20.3, 0);
      close.add(5, 20, 0);
      one_width.add(8, 30, 0);
    }
    const double weak[] = {.5, .5, .5, .5, .5, .5, .5};
    const double strong[] = {.99, .99, .99, .99, .99, .99, .99};
    const double easy_start[] = {.99, .99, .99, .99, .5, .5, .5};
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kFirstChecks; i++) {
      EXPECT(s.choose(weak, w, 4) == 7, "shortened before calibration");
      s.add(7, 0);
    }
    EXPECT(s.choose(weak, empty_width, 4) == 7, "cut with no timed width");
    // The one-draft width is unsafe on weak, but can show that verification has little room to get faster.
    auto gated = s;
    for (double first : {20.0, 19.5, 10.0}) {
      RoundTimes price;
      for (int i = 0; i < 2; ++i) price.add(8, 20, 0), price.add(2, first, 0);
      EXPECT(gated.choose(weak, price, 10) == (first == 10 ? 4u : 7u),
             "probe gate with a timed unsafe prefix: %g", first);
    }
    auto plain = one_width;
    for (int i = 0; i < 2; ++i) plain.add(1, 30, 0);
    EXPECT(engine::SingleDrafts{s}.choose(weak, plain, 4) == 4, "plain timing blocked a prefix probe");
    auto stale = s;
    auto old = one_width;
    for (int i = 0; i < 2; ++i) old.add(2, 40, 0);
    for (uint32_t i = engine::kFirstChecks; i < engine::kSharedCheck; ++i) stale.add(7, 0);
    EXPECT(stale.choose(weak, old, 4) == 4, "stale narrower price permanently blocked remeasurement");
    stale.add(7, 7);
    EXPECT(stale.choose(weak, old, 4) == 7, "ignored a full match when retrying a flat width");
    // The four-draft check used to cost as much as seven. Only a fresh check can reveal a drop.
    auto changed = s;
    auto prices = flat;
    uint32_t trials = 0;
    for (int i = 0; i < 32; ++i) {
      const uint32_t k = changed.choose(weak, prices, 4);
      EXPECT(k == 7 || k == 4, "retried an unsafe prefix");
      if (k == 4) {
        EXPECT(i >= 4, "retried a priced width without eight misses");
        ++trials;
      }
      prices.add_solo(k + 1, k == 4 ? 8 : 20, 0);
      changed.add(k, 0);
    }
    EXPECT(trials > 2, "did not adopt a cheaper prefix after remeasurement");
    auto cold = s;
    EXPECT(cold.choose(strong, one_width, 4) == 7, "cold start cut a confident block");
    EXPECT(cold.choose(weak, one_width, 4) == 4, "cold start did not probe a safe shorter width");
    EXPECT(cold.choose(weak, one_width, 4) == 7, "repeated an unobserved probe");
    cold.add(4, 0);
    RoundTimes unsettled = one_width;
    unsettled.add(6, 22, 0);
    EXPECT(cold.choose(weak, unsettled, 4) == 5, "did not finish timing unsettled width");
    for (int i = 0; i < 30; ++i) {
      cold.add(7, 0);
      EXPECT(cold.choose(weak, one_width, 4) == 7, "unproductive probes did not back off");
    }
    cold.add(7, 0);
    EXPECT(cold.choose(weak, one_width, 4) == 4, "never retried a cold probe");
    EXPECT(s.choose(weak, w, 4) == 4, "missed cheap measured prefix");
    EXPECT(s.choose(strong, w, 4) == 7, "past misses cut a confident block");
    EXPECT(s.choose(easy_start, w, 4) == 7, "cut into high-probability prefix");
    EXPECT(s.choose(weak, flat, 4) == 7 && s.choose(weak, close, 4) == 7, "no material speed gain on flat curve");
    EXPECT(s.choose(weak, w, 600) == 7, "ignored the next full drafting pass");
    EXPECT(s.choose({}, w, 4) == 0 && s.choose(std::span(weak).first(1), w, 4) == 1, "extended proposal");
    for (int i = 0; i < 3; i++) s.add(4, 0);
    EXPECT(s.choose(weak, w, 4) == 7, "missing full check on the eighth pass");
    EXPECT(engine::SingleDrafts{}.choose(weak, w, 4) == 7, "learned from another request");
  }
  {
    // Before the pass, a cheap full block buys insurance against a change in the text.
    RoundTimes window, blocks, cheap;
    DraftOdds hard, easy;
    for (int i = 0; i < 100; ++i) {
      hard.layer_round(0, 1, 7, 1);
      easy.layer_round(7, 7, 7, 7);
    }
    for (int i = 0; i < 2; ++i) {
      window.add(2, 10, 0);
      blocks.add(8, 6, 0);
      cheap.add(8, 2.1, 0);
      cheap.add(4, 2, 0);
    }
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) {
      EXPECT(s.request(hard, window, blocks) == 7, "short request before calibration");
      s.add(1, 0);
    }
    EXPECT(s.request(hard, window, cheap) == 7, "bought too little insurance for a cheap block");
    EXPECT(s.request(easy, window, blocks) == 7, "ignored a likely tail");
    RoundTimes marginal;
    for (int i = 0; i < 2; ++i) marginal.add(8, 1.5, 0);
    auto cautious = s;
    EXPECT(cautious.request(hard, window, marginal) == 7, "the optimistic saving did not cover a probe");
    for (int i = 0; i < 2; ++i) marginal.add(4, .75, 0);
    EXPECT(cautious.request(hard, window, marginal) == 3, "charged the probe reserve on a measured choice");
    auto safe = s;
    EXPECT(safe.request(placed(1, {1, 1, .5, .5, 0}).front(), window, blocks) == 4,
           "a likely fourth draft ruled out a safe trial of four");
    EXPECT(s.request(hard, window, blocks) == 3, "no trial of a smaller block");
    EXPECT(s.request(hard, window, blocks) == 7, "retried an unobserved request");
    blocks.add(4, 1, 0);
    s.add(1, 0);
    EXPECT(s.request(hard, window, blocks) == 3, "did not finish measuring");
    s.add(1, 0);
    EXPECT(s.request(hard, window, blocks) == 7, "used a single timing after two attempts");
    blocks.add(4, 1, 0);
    EXPECT(s.request(hard, window, blocks) == 3, "ignored a measured saving");
    auto saturated = s;
    saturated.add(3, 3, 4, -1, 3);
    EXPECT(saturated.request(hard, window, blocks) == 7, "short block hid a longer run of matches");
    for (int i = 0; i < 5; ++i) s.add(0, 0);
    EXPECT(s.request(hard, window, blocks) == 7, "missed the periodic full request");
    s.add(0, 0);
    EXPECT(s.request(hard, window, blocks) == 3, "empty proposals stopped adaptation");
  }
  {
    // Two matches leave room to try four drafts, but never three. No other request has priced three.
    const auto odds = placed(1, {1, 1, 0}).front();
    RoundTimes target, block;
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) {
      target.add(4, 10, 0);
      block.add(8, 8, 0);
      s.add(3, 2);
    }
    auto stale = s;
    auto priced = block;
    for (int i = 0; i < 2; ++i) priced.add(4, 8, 0);
    EXPECT(stale.request(odds, target, priced) == 7, "ignored the recent price of three drafts");
    for (uint32_t i = 0; i < engine::kSharedCheck * engine::kSharedCheck; ++i) stale.add(3, 2);
    EXPECT(stale.request(odds, target, priced) == 4, "a stale price for three drafts ruled out four forever");

    for (int i = 0; i < 2; ++i) {
      EXPECT(s.request(odds, target, block) == 4, "could not probe four drafts without a price for three");
      block.add(5, 5, 0);
      s.add(3, 2, 3, -1, 4);
    }
    EXPECT(s.request(odds, target, block) == 4, "ignored a measured saving at four drafts");
  }
  {
    // Both blocks match once. The shorter one can still cost more if it sends extra rows to the verifier.
    const auto odds = placed(1, {1, 0}).front();
    RoundTimes target, block;
    for (int i = 0; i < 2; ++i) {
      target.add(2, 10, 0);
      target.add(4, 16, 0);
      block.add(8, 5, 0);
      block.add(4, 3, 0);
    }
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) s.add(1, 1, 2, -1, 7, 5);
    EXPECT(s.request(odds, target, block) == 3, "missed a cheaper draft with the same yield");
    for (int i = 0; i < 4; ++i) s.add(3, 1, 2, -1, 3, 3);
    EXPECT(s.request(odds, target, block) == 7, "extra verification cost more than the shorter draft saved");
  }
  {
    // Only the first pick is ever made. A short request need not keep even that prediction.
    DraftOdds odds;
    odds.place_checked[0] = odds.place_tried[1] = 1;
    odds.place_accepted[0] = 0.5;
    RoundTimes target, block, flat;
    for (int i = 0; i < 2; ++i) {
      target.add(2, 10, 0);
      block.add(8, 5, 0);
      block.add(4, 4.5, 0);
      flat.add(8, 0.3, 0);
    }
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) s.add(1, i % 2);
    EXPECT(s.request(odds, target, flat) == 7, "probed a saving too small even at half cost");
    EXPECT(s.request(odds, target, block) == 3, "ignored a cheaper pass with the same expected yield");
    s.add(1, 0, 1, -1, 3);
    EXPECT(s.request(odds, target, block) == 7, "credited a shortened block for the full block's yield");
    for (uint32_t i = 1; i < engine::kSharedCheck * engine::kSharedCheck; ++i) {
      EXPECT(s.request(odds, target, block) == 7, "a full request erased evidence against a shorter block");
      s.add(1, i % 2);
    }
    EXPECT(s.request(odds, target, block) == 3, "a stale loss kept the full width forever");
  }
  {
    // A shift where only the full block matches must be visible despite repeated short misses.
    DraftOdds odds;
    RoundTimes target, block;
    engine::SingleDrafts s;
    for (int i = 0; i < 256; ++i) {
      const uint32_t d = s.request(odds, target, block);
      const uint32_t hit = i >= 128 && d == 7;
      block.add(1 + d, d == 7 ? 5 : 2.5, 0);
      target.add(2, 10, 0);
      odds.layer_round(hit, 1, d, 1);
      s.add(1, hit, hit + 1, -1, d);
      if (i == 125) EXPECT(d == 3, "ignored the cheap short request");
      if (i >= 144 && i < 180) EXPECT(d == 7, "a short miss devalued the full request");
    }
  }
  {
    // The same two drafts reach the verifier from either request, and only the first matches.
    const auto odds = placed(1, {1, 0}).front();
    RoundTimes target, block;
    engine::SingleDrafts s;
    auto short_requests = [&](double full_ms, double short_ms) {
      uint32_t shorter = 0;
      for (int i = 0; i < 128; ++i) {
        const uint32_t d = s.request(odds, target, block);
        EXPECT(d == 3 || d == 7, "unexpected request depth %u", d);
        shorter += d == 3;
        block.add_solo(d + 1, d == 7 ? full_ms : short_ms, 0);
        target.add_solo(3, 10, 0);
        s.add(2, 1, 2, -1, d, block.ms(d + 1));
      }
      return shorter;
    };
    EXPECT(short_requests(1, .9) < 32, "shortened a cheap full request");
    EXPECT(short_requests(4, .9) > 96, "did not shorten after full requests became expensive");
    EXPECT(short_requests(4, 5) < 32, "kept shortening after short requests became expensive");
  }
  {
    // Four drafts keep the first likely picks. The discarded tail never matches.
    const double proposal[] = {1, .2, .6, .6, 0, 0, 0};
    constexpr double block_ms = 2;
    RoundTimes target;
    engine::SingleDrafts s;
    auto prefix_checks = [&](double wide_ms, double prefix_ms) {
      uint32_t cuts = 0;
      for (int i = 0; i < 128; ++i) {
        const uint32_t k = s.choose(proposal, target, block_ms);
        EXPECT(k == 4 || k == 7, "unexpected verification depth %u", k);
        cuts += k == 4;
        const bool cheaper = target.add_solo(k + 1, k > 4 ? wide_ms : prefix_ms, 0);
        s.add(k, 1, 2, -1, 7, block_ms, cheaper);
      }
      return cuts;
    };
    EXPECT(prefix_checks(3, 3) < 32, "cut a cheap wide check");
    EXPECT(prefix_checks(8, 3) > 96, "did not cut after wide checks became expensive");
    EXPECT(prefix_checks(8, 10) < 32, "kept cutting after prefix checks became expensive");
  }
  for (bool wider : {false, true}) {
    // A wider proposal last seen on different text must not hide a rise at the current width.
    const double proposal[] = {.95, .02};
    RoundTimes target;
    engine::SingleDrafts s;
    for (int i = 0; i < 64; ++i) {
      for (uint32_t rows = 2; rows <= (wider ? 4u : 3u); ++rows) target.add_solo(rows, 10, 0);
      s.add(2, 1);
    }
    auto cuts = [&](double price) {
      uint32_t shorter = 0;
      for (int i = 0; i < 64; ++i) {
        const uint32_t k = s.choose(proposal, target, 2);
        shorter += k == 1;
        const bool cheaper = target.add_solo(k + 1, k == 2 ? price : 10, 0);
        s.add(k, 1, 2, k == 1 ? 0 : -1, 7, 2, cheaper);
      }
      return shorter;
    };
    for (double spike : {18., 200.}) {
      target.add_solo(3, spike, 0);
      EXPECT(cuts(10) <= 2, "a single delay bought repeated cuts");
    }
    EXPECT(cuts(30) > 40, "an old wider price hid the cost of the current check");
    EXPECT(cuts(10) < 24, "kept cutting after the current price recovered");
  }
  {
    RoundTimes target;
    for (int i = 0; i < 64; ++i) {
      const uint32_t misses = (i % 2) * 4;
      target.add_solo(3, 10 + misses, misses);
      target.add_solo(4, 10, 0);
    }
    EXPECT(target.miss_ms() > .99 && std::abs(target.cut_ms(3) - target.ms(3)) < 1e-5,
           "charged the current width twice for its misses: miss %g, cut %g vs fit %g",
           target.miss_ms(), target.cut_ms(3), target.ms(3));
  }
  {
    // A fitted cost per miss can make a narrower window look cheaper even when its own runs cost more.
    RoundTimes slow, fast;
    engine::SingleDrafts s;
    for (uint32_t i = 0; i < engine::kFirstChecks; ++i) {
      const uint32_t misses = 1 + i % 3;
      slow.add(2, 19 + misses, misses);
      fast.add(2, 1 + misses, misses);
      slow.add(3, 3 + misses, misses);
      fast.add(3, 3 + misses, misses);
      s.add(2, 0);
    }
    const double weak[] = {.1, .1};
    EXPECT(s.choose(weak, fast, 2) == 1, "missed a cheap prefix with expert misses");
    EXPECT(s.choose(weak, slow, 2) == 2, "a cheaper wider window hid the measured cost of a cut");
  }
  {
    // Declining a nonempty proposal needs a measured plain step. Its bonus still tests the first pick.
    RoundTimes w;
    w.add(1, 6, 0);
    for (int i = 0; i < 2; ++i) w.add(2, 10, 0);
    engine::SingleDrafts s;
    for (int i = 0; i < 4; ++i) s.add(1, 0), s.first(false);
    const double weak[] = {.05}, strong[] = {.95};
    EXPECT(s.choose(weak, w, 2) == 1, "inferred a cheap direct step");
    w.add(1, 6, 0);
    EXPECT(s.choose(weak, w, 2) == 0 && s.choose(strong, w, 2) == 1, "plain step ignored the proposal");
    s.add(0, 0, 1, 1);
    s.first(true);
    EXPECT(s.agreement() == 3.0 / 8 && s.choose(weak, w, 2) == 1, "ignored a matching omitted pick");
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) s.add(0, 0, 1, 0), s.first(false);
    EXPECT(s.agreement() == 2.0 / 11 && s.choose(weak, w, 2) == 0, "never recovered after a cut");
    RoundTimes jitter;
    jitter.add(1, 4, 0);
    jitter.add(1, 40, 0);
    for (int i = 0; i < 2; ++i) jitter.add(2, 12, 0);
    EXPECT(s.choose(weak, jitter, 2) == 1, "direct step ignored its observed time");
    engine::SingleDrafts greedy;
    for (int i = 0; i < 36; ++i) greedy.add(1, 0), greedy.first(false);
    EXPECT(greedy.choose(strong, w, 2) == 1, "overruled the score with too few first misses");
    greedy.add(1, 0);
    greedy.first(false);
    EXPECT(greedy.choose(strong, w, 2) == 0, "trusted a confident but persistently wrong first pick");
    greedy.add(0, 0, 1, 1);
    greedy.first(true);
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) greedy.add(1, 1), greedy.first(true);
    EXPECT(greedy.choose(weak, w, 2) == 1, "forgot recent first matches");
  }
  for (uint32_t keep : {0u, 1u}) {
    // Only the final pick misses. No longer prefix is available to probe.
    const double scores[] = {.95, .04};
    const uint32_t n = keep + 1;
    const auto proposal = std::span(scores).last(n);
    for (double price : {0.0, 20.0, 25.2}) {
      engine::SingleDrafts s;
      RoundTimes w;
      auto observe = [&](uint32_t k, double ms) {
        const bool cheaper = w.add_solo(k + 1, ms, 0);
        s.add(k, keep, keep + 1, k == keep ? 0 : -1, STEP_MAX_RUN - 1, 2, cheaper);
        s.first(keep != 0);
      };
      for (uint32_t i = 0; i < engine::kSharedCheck; ++i) {
        if (price > 0) w.add(keep + 1, price, 0);
        observe(n, 10);
      }
      // Every eighth check is a control, leaving 63 eligible choices in nine groups.
      for (uint32_t i = 0; i < (engine::kSharedCheck + 1) * engine::kSharedCheck; ++i) {
        EXPECT(s.choose(proposal, w, 2) == n, "retried depth %u too soon at %u", keep, i);
        observe(n, 10);
      }
      if (price != 20) {
        // At 25.2 the extra cost fits the trial budget only if the lost match is free.
        EXPECT(s.choose(proposal, w, 2) == n, "retried depth %u at price %g", keep, price);
        continue;
      }
      auto hit = s;
      hit.add(n + 1, n);
      hit.first(true);
      for (uint32_t i = 0; i < engine::kFirstChecks; ++i) hit.add(n, keep), hit.first(keep != 0);
      EXPECT(hit.choose(proposal, w, 2) == n, "cut despite a recent match past depth %u", keep);
      EXPECT(s.choose(proposal, w, 2) == keep, "stale price blocked depth %u", keep);
      observe(keep, 2);
      EXPECT(s.choose(proposal, w, 2) == keep, "did not confirm a price drop at depth %u", keep);
      observe(keep, 2);
      EXPECT(s.choose(proposal, w, 2) == keep, "ignored a cheaper depth %u", keep);
    }
  }
  {
    // Only an actual recent hit at the default stop can justify an extra row.
    engine::SingleDrafts s;
    RoundTimes w;
    for (int i = 0; i < 4; ++i) s.add(0, 0);
    for (int i = 0; i < 2; ++i) w.add(1, 10, 0);
    w.add(2, 11, 0);
    auto cold = s;
    cold.boundary(.4, true);
    EXPECT(cold.choose({}, w, 2, .4) == 0, "promoted at an unmeasured width");
    w.add(2, 11, 0);
    EXPECT(s.choose({}, w, 2, .4) == 0, "promoted without a hit");
    s.boundary(1, true);
    EXPECT(s.choose({}, w, 2, .104) == 0, "did not charge the margin on the wider round");
    EXPECT(s.choose({}, w, 2, .4) == 1 && s.choose({}, w, 2, .4, 8) == 0, "ignored confirmation cost");
    const double unlikely[] = {.1};
    for (int i = 0; i < 2; ++i) w.add(3, 12, 0);
    EXPECT(s.choose(unlikely, w, 2, .4) == 1, "priced an unreachable extra pick independently");
    RoundTimes spike;
    for (int i = 0; i < 2; ++i) {
      spike.add(2, 10, 0);
      spike.add(3, 20, 0);
      spike.add(4, 11, 0);
    }
    const double likely[] = {.9};
    EXPECT(s.choose(likely, spike, 4, .4) == 1, "a cheaper wider window hid the actual cost of an extra row");
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) s.add(0, 0, 1), s.boundary(.4, false);
    EXPECT(s.choose({}, w, 2, .4) == 0, "kept a stale hit");
    for (uint32_t i = 0; i < engine::kSharedCheck; ++i) s.add(0, 0, 1), s.boundary(.01, true);
    EXPECT(s.choose({}, w, 2, .01) == 1, "a low score hid repeated matching bonuses");
  }
  {
    // A stopped pick can keep either verifier width from seeing a lower price.
    constexpr double block = 2, chance = .4;
    constexpr uint32_t refresh = engine::kSharedCheck * engine::kSharedCheck;
    auto observe = [&](engine::SingleDrafts &s, RoundTimes &w, uint32_t depth, double ms) {
      const bool cheaper = w.add_solo(depth + 1, ms, 0);
      s.add(depth, depth, depth + 1, -1, STEP_MAX_RUN - 1, block, cheaper);
      s.boundary(chance, true);
      return cheaper;
    };
    for (const uint32_t normal : {0u, 1u}) {
      const uint32_t other = 1 - normal;
      const double before[] = {normal ? 15.0 : 6.0, 16.0};
      const double lower = other ? 6.5 : 6.0;
      engine::SingleDrafts s;
      RoundTimes w;
      for (uint32_t i = 0; i < 2 * engine::kSharedCheck; ++i) {
        w.add(1, before[0], 0);
        w.add(2, before[1], 0);
      }
      for (uint32_t i = 0; i < engine::kFirstChecks; ++i) observe(s, w, other, before[other]);
      for (uint32_t i = 1; i < refresh; ++i) {
        EXPECT(s.choose({}, w, block, chance) == normal, "rechecked depth %u too early at %u", other, i);
        observe(s, w, normal, before[normal]);
      }
      EXPECT(s.choose({}, w, block, chance) == other, "did not recheck stale depth %u", other);

      auto steady = s;
      auto same_price = w;
      observe(steady, same_price, other, before[other]);
      EXPECT(steady.choose({}, same_price, block, chance) == normal, "repeated an unchanged price at %u", other);

      EXPECT(observe(s, w, other, lower), "did not flag a sharp price drop at %u", other);
      EXPECT(w.observed_ms(other + 1) > lower, "replaced the price at %u without confirmation", other);
      EXPECT(s.choose({}, w, block, chance) == other, "did not confirm a lower price at %u", other);
      EXPECT(!observe(s, w, other, lower), "asked to confirm the price at %u twice", other);
      for (uint32_t i = 0; i < engine::kSharedCheck; ++i) {
        EXPECT(s.choose({}, w, block, chance) == other, "did not switch to the cheaper depth %u", other);
        observe(s, w, other, lower);
      }
    }
  }
  {
    // A mismatch at the second draft gives no label for the stop after it.
    engine::SingleDrafts s;
    RoundTimes w;
    for (int i = 0; i < 2; ++i) {
      w.add(3, 12, 0);
      w.add(4, 14, 0);
    }
    const double likely[] = {.85, .85};
    for (uint32_t i = 0; i < engine::kFirstChecks; ++i) s.add(2, 2, 3);
    s.boundary(.39, true);
    EXPECT(s.choose(likely, w, 5, .39) == 3, "ignored a matching stop");
    for (uint32_t i = 1; i < engine::kSharedCheck; ++i) s.add(3, 1, 2);
    EXPECT(s.choose(likely, w, 5, .39) == 3, "counted an earlier mismatch as a failed stop");
    s.add(3, 1, 2);
    EXPECT(s.choose(likely, w, 5, .39) == 2, "an unreachable stop kept its old hit");
    s.add(2, 2, 3);
    s.boundary(.39, true);
    EXPECT(s.choose(likely, w, 5, .39) == 3, "a fresh bonus match did not restore the extra row");
  }
  {
    // Only the three matches and the first mismatch are evidence, regardless of the remaining width.
    engine::SingleDrafts s;
    s.add(7, 3);
    EXPECT(s.agreement() == 5.0 / 7, "counted an unchecked suffix");
    s.add(3, 3);
    s.add(0, 0);
    EXPECT(s.agreement() == 8.0 / 10, "invented a mismatch at a cut or empty block");
    s.add(7, 0, 1);
    EXPECT(s.agreement() == 8.0 / 11, "lost a terminal mismatch");
    s.add(7, 5, 2);
    EXPECT(s.agreement() == 10.0 / 13, "counted matches past the terminal pick");
    for (uint32_t i = 0; i < engine::kSharedCheck; i++) s.add(5, 0);
    EXPECT(s.agreement() == 2.0 / 11, "stale agreement");

    // The third pick is the first omitted at depth two. A weaker proposal can stop at one.
    const double safe[] = {1, 1, .05, .1, .1, .1, .1};
    const double risky[] = {1, 1, .051, .1, .1, .1, .1};
    const double weak[] = {.1, .1, .1, .1, .1, .1, .1};
    RoundTimes steep;
    for (int i = 0; i < 2; i++) {
      steep.add(2, 5, 0);
      steep.add(3, 10, 0);
      steep.add(4, 25, 0);
    }
    steep.add(8, 70, 0);
    EXPECT(s.choose(weak, steep, 4) == 7, "used a single full timing");
    steep.add(8, 70, 0);
    EXPECT(s.choose(weak, steep, 4) == 1, "missed a cheap single draft");
    EXPECT(s.choose(safe, steep, 4) == 2 && s.choose(risky, steep, 4) == 3, "wrong 5%% boundary");
    EXPECT(s.choose(std::span(weak).first(2), steep, 4) == 1, "kept a weak second draft");

    // No expected lost tokens: the complete-round ratio alone must exceed 1.02.
    const double free_tail[] = {1, 1, 0, 0, 0, 0, 0};
    for (double full : {46.99, 47.0, 47.01}) {
      RoundTimes price;
      for (int i = 0; i < 2; i++) price.add(8, full, 0), price.add(4, 46, 0);
      price.add(3, 1, 0);
      EXPECT(s.choose(free_tail, price, 4) == (full > 47 ? 3u : 7u), "2%% gate or untimed prefix: %g", full);
    }

    // RoundTimes spike clamping: neither a 2nd-run spike nor a later 4x spike may poison net times or miss_ms_,
    // while observed_ms() stays unclamped so plain-step guard_skip does not underprice genuine latency increases.
    RoundTimes sp2;
    sp2.add(6, 44.0, 0);
    sp2.add(6, 95.0, 0);  // 2nd-run jitter spike must not replace 44 ms with 95 ms
    EXPECT(sp2.seen() == 1 && sp2.ms(6) < 60.0 && sp2.observed_ms(6) > 65.0,
           "2nd-run spike handling: ms=%g obs=%g", sp2.ms(6), sp2.observed_ms(6));
    RoundTimes sp;
    for (int i = 0; i < 4; i++) sp.add(2, 28.0 + 0.01 * (i * 20), 400 + i * 20);
    for (int i = 0; i < 4; i++) sp.add(6, 46.0 + 0.01 * (i * 40), 1200 + i * 40);
    sp.add(2, 120.0, 600);  // single 4x spike
    EXPECT(sp.miss_ms() < 0.1 && sp.net(2) > 10.0 && sp.ms(6) < 80.0, "spike poisoned RoundTimes: %g %g %g",
           sp.miss_ms(), sp.net(2), sp.ms(6));
    // Plain-step protection under 20, 80 ms plain observations vs 40, 40 ms 8-row observations.
    RoundTimes plain_guard;
    plain_guard.add(4, 20.0, 0), plain_guard.add(4, 80.0, 0);
    plain_guard.add(8, 40.0, 0), plain_guard.add(8, 40.0, 0);
    EXPECT(plain_guard.observed_ms(4) > 50.0, "observed_ms clamped plain step: %g", plain_guard.observed_ms(4));
    EXPECT(choose_shared_drafts(placed(4, {0.4}), 7, 8, plain_guard, WindowTimes{}, 0, nullptr, true).even ==
               v({1, 1, 1, 1}),
           "clamping weakened plain-step guard");

    // With guard_skip, cold shared warm-up times the even split first, then wide, reaching seen() == 2 in 4 rounds.
    RoundTimes cold;
    WindowTimes dr;
    const auto three = placed(3, {0.9});
    const SharedChoice c0 = choose_shared_drafts(three, 7, 16, cold, dr, 0, nullptr, true);
    EXPECT(c0.even == v({2, 2, 1}) && c0.wide.empty(), "guard_skip should time even split first");
    cold.add(8, 30, 0);
    cold.add(8, 30, 0);
    const SharedChoice c1 = choose_shared_drafts(three, 7, 16, cold, dr, 0, nullptr, true);
    EXPECT(c1.wide == v({3, 3, 3}), "guard_skip should time wide after even is timed");
    cold.add(12, 42, 0);
    cold.add(12, 42, 0);
    EXPECT(cold.seen() == 2, "warm-up should reach seen()==2 in 4 rounds");

    // Two-writer warm-up progresses past width 6 ({2, 2}) by probing width 8 ({3, 3}) once width 6 is timed.
    RoundTimes two_w;
    const auto two = placed(2, {0.9});
    EXPECT(choose_shared_drafts(two, 7, 16, two_w, dr, 0, nullptr, true).even == v({2, 2}), "two-writer initial even");
    two_w.add(6, 30, 0), two_w.add(6, 30, 0);
    engine::RoundTrial pair;
    EXPECT(pair.warmup(choose_shared_drafts(two, 7, 16, two_w, dr, 0, nullptr, true)) == v({3, 3}),
           "two-writer warm-up stalled at width 6");
    // Both writers stop before the third draft. A narrower choice must produce the second timing.
    for (uint32_t first_cap : {1u, 2u}) {
      RoundTimes times;
      engine::RoundTrial trial;
      for (uint32_t i = 0; i < 6 && times.seen() < 2; i++) {
        const auto d = trial.warmup(choose_shared_drafts(two, 7, 16, times, dr, i, nullptr, true));
        times.add(2 + std::min(d[0], first_cap) + std::min(d[1], 2u), 30, 0);
      }
      EXPECT(times.seen() == 2 && times.timed(4), "stalled with slot 0 capped at %u", first_cap);
    }

    // Warm-up must not stall when probability stops make actual verification width narrower than requested even width.
    RoundTimes short_even;
    const auto four = placed(4, {0.9});
    EXPECT(choose_shared_drafts(four, 7, 16, short_even, dr, 0, nullptr, true).wide.empty(), "even first");
    short_even.add(7, 35, 0);
    short_even.add(7, 35, 0);  // actual width 7 (< requested 8) still sets seen() == 1
    EXPECT(choose_shared_drafts(four, 7, 16, short_even, dr, 0, nullptr, true).wide == v({3, 3, 3, 3}),
           "warm-up stalled waiting for requested even width");

    // Alternating empty and trimmed solo proposals must keep both 1st- and 2nd-draft availability unbiased.
    DraftOdds alt;
    for (int i = 0; i < 64; i++) {
      alt.layer_round(0, 0, 7, 0, true);
      alt.layer_round(1, 1, 7, 7, false);
    }
    EXPECT(alt.place_drafts(1) > 0.45 && alt.place_drafts(1) < 0.55, "biased 1st-draft availability: %g",
           alt.place_drafts(1));
    DraftOdds alt2;
    for (int i = 0; i < 64; i++) {
      alt2.layer_round(0, 1, 7, 1, true);   // probability stop after 1st draft
      alt2.layer_round(1, 1, 7, 7, false);  // 7 generated, trimmed to 1 verified
    }
    const auto dm2 = alt2.drafts_made(2);
    EXPECT(dm2[2] > 0.45 && dm2[2] < 0.55, "biased 2nd-draft availability after trim: %g", dm2[2]);
  }

  // A cheap extrapolation of a plain step must not suppress every writer's proposals. Once measured,
  // a clear win can still select zero, while a marginal win keeps gathering acceptance evidence.
  {
    RoundTimes w;
    WindowTimes dr;
    auto choose = [&](double acceptance, bool guarded) {
      return choose_shared_drafts(placed(4, {acceptance}), 7, 8, w, dr, 0, nullptr, guarded).even;
    };
    for (int i = 0; i < 2; i++) {
      w.add(6, 30, 0);
      w.add(8, 40, 0);
    }
    w.add(4, 20, 0);
    EXPECT(choose(0.4, false) == v({0, 0, 0, 0}), "unguarded choice");
    EXPECT(choose(0.4, true) == v({1, 1, 1, 1}), "inferred plain step");
    w.add(4, 25, 0);
    EXPECT(choose(0.58, true) == v({1, 1, 1, 1}), "marginal plain step");
    EXPECT(choose(0.4, true) == v({0, 0, 0, 0}), "measured plain step");
    EXPECT(choose_shared_drafts(placed(8, {1}), 7, 8, w, dr, 0, nullptr, true).even == v({0, 0, 0, 0, 0, 0, 0, 0}),
           "no spare rows");
  }

  // The drafts of several slots, with times like the cards' (windows of 2 rows 20 ms, 4 23.4, 6 27.3, 8 32.2, 9 40,
  // 12 44, 16 48.1; the draft layer's pass 4.5 ms up to 8 rows and 6.5 past) and no misses.
  {
    RoundTimes w;
    WindowTimes dr;
    const double t[] = {0, 0, 20, 0, 23.4, 0, 27.3, 0, 32.2, 40, 0, 0, 44, 0, 0, 0, 48.1};
    for (int i = 0; i < 4; i++)
      for (uint32_t r = 1; r <= 16; r++)
        if (t[r] > 0) w.add(r, t[r], 0), dr.add(r, r > 8 ? 6.5 : 4.5);
    auto even = [&](const std::vector<DraftOdds> &s, uint32_t dmax, uint32_t rows, const RoundTimes &win) {
      return choose_shared_drafts(s, dmax, rows, win, dr).even;
    };
    // The wide count the trial may take by the estimates: one ahead, or one before two widths are timed.
    auto wide = [&](const std::vector<DraftOdds> &s, uint32_t dmax, uint32_t rows, const RoundTimes &win) {
      const SharedChoice c = choose_shared_drafts(s, dmax, rows, win, dr);
      return c.wide_ahead || c.wide_ms == 0 ? c.wide : std::vector<uint32_t>{};
    };
    // No window timed: the even split 2 each of 8 rows; until two widths are timed, the wide count 3 each of 16 rows
    // where that is more than 8.
    RoundTimes first;
    EXPECT(even(slots(2, 3, 3), 7, 16, first) == v({2, 2}), "no times");
    EXPECT(wide(slots(2, 3, 3), 7, 16, first).empty(), "no times: 3 each of 2 slots is 8 rows");
    EXPECT(even(slots(3, 3, 3), 7, 16, first) == v({2, 2, 1}), "no times, 3 slots");
    EXPECT(wide(slots(3, 3, 3), 7, 16, first) == v({3, 3, 3}), "no times, 3 slots, wide");
    // Every draft accepted: the even split is 3 each (8 tokens in 32.2 ms); 7 each is 16 in 54.6 ms with the draft
    // layer's pass, against 8 in 36.7, faster for both.
    EXPECT(even(slots(2, 3, 3), 7, 16, w) == v({3, 3}), "sure");
    EXPECT(wide(slots(2, 3, 3), 7, 16, w) == v({7, 7}), "sure, wide");
    const SharedChoice sure = choose_shared_drafts(slots(2, 3, 3), 7, 16, w, dr);
    EXPECT(std::fabs(sure.wide_tokens - 16) < 1e-6 && std::fabs(sure.wide_ms - 54.6) < 1e-6 &&
               std::fabs(sure.even_tokens - 8) < 1e-6 && std::fabs(sure.even_ms - 36.7) < 1e-6,
           "sure, estimates: %g %g %g %g", sure.wide_tokens, sure.wide_ms, sure.even_tokens, sure.even_ms);
    // Four slots: 1 each of 8 rows (8 tokens in 36.7 ms), 3 each of 16 (16 in 54.6).
    EXPECT(even(slots(4, 3, 3), 7, 16, w) == v({1, 1, 1, 1}), "sure, 4 slots");
    EXPECT(wide(slots(4, 3, 3), 7, 16, w) == v({3, 3, 3, 3}), "sure, 4 slots, wide");
    // Two thirds accepted at every place: 2 each of 8 rows (4.2 tokens in 31.8 ms) beats 1 and 3, and every count of
    // more rows.
    EXPECT(even(placed(2, {2.0 / 3}), 7, 16, w) == v({2, 2}), "two thirds");
    EXPECT(wide(placed(2, {2.0 / 3}), 7, 16, w).empty(), "two thirds, wide");
    // Four slots accepting 0.68, 0.43 and 0.44 at the first three places: 1 each (6.7 tokens in 36.7 ms) beats 3 each
    // of 16 rows (8.4 in 54.6). At 0.82 for every place, 3 each would give 12.2 and be taken. On edits (0.98, 0.81,
    // 0.87) 3 each gives 13.9 against 7.9 and is taken.
    EXPECT(even(placed(4, {0.68, 0.43, 0.44}), 7, 16, w) == v({1, 1, 1, 1}), "prose, 4 slots");
    EXPECT(wide(placed(4, {0.68, 0.43, 0.44}), 7, 16, w).empty(), "prose, 4 slots, wide");
    EXPECT(wide(placed(4, {0.82}), 7, 16, w) == v({3, 3, 3, 3}), "one acceptance for every place, wide");
    EXPECT(wide(placed(4, {0.98, 0.81, 0.87}), 7, 16, w) == v({3, 3, 3, 3}), "edits, 4 slots, wide");
    // Three slots on prose as a log of every round on the cards had three writers: drafts made accepted 0.83, 0.74
    // and 0.65 at the first three places, made 0.81, 0.73 and 0.53 of the times asked for. 2, 2 and 1 make 3.6
    // drafts (5.74 tokens in 33.4 ms) and beat 1 each (2.4 drafts, 5.02 tokens in 30.7 ms); priced at the rows asked
    // (36.7 and 31.8 ms), 1 each was ahead. 2 each of 16 rows (6.11 tokens in 36.4 ms, 9 rows in 1 round of 5) and 3
    // each (6.48 in 39.9) are not taken.
    const std::vector<DraftOdds> prose = placed(3, {0.83, 0.74, 0.65}, {0.81, 0.73, 0.53});
    EXPECT(even(prose, 7, 16, w) == v({2, 2, 1}), "prose, 3 slots, drafts not made");
    EXPECT(wide(prose, 7, 16, w).empty(), "prose, 3 slots, drafts not made, wide");
    // Rows dear with misses (150 a row at 0.025 ms): at 0.3 a draft no drafts beat 1 each, but only once each slot's
    // first draft is measured; before, 1 each.
    RoundTimes missing;
    for (int i = 0; i < 4; i++)
      for (uint32_t r : {4u, 8u}) missing.add(r, t[r] + 0.025 * 150 * r, 150 * r);
    EXPECT(even(placed(4, {0.3}), 7, 16, missing) == v({0, 0, 0, 0}), "dear rows, measured");
    std::vector<DraftOdds> fresh = placed(4, {0.3});
    for (DraftOdds &o : fresh) o.first_checks = engine::kFirstChecks - 1;
    EXPECT(even(fresh, 7, 16, missing) == v({1, 1, 1, 1}), "dear rows, not measured yet");
    // Nothing accepted: no drafts.
    EXPECT(even(slots(2, 0, 3), 7, 16, w) == v({0, 0}), "never accepted");
    EXPECT(wide(slots(2, 0, 3), 7, 16, w).empty(), "never accepted, wide");
    // One slot that accepts all and one that accepts none: more rows give more tokens in all (9 in 54.6 ms against
    // 5 in 36.7), but the slot that accepts none, the slowest, writes slower in the longer round, so there is no wide
    // count.
    std::vector<DraftOdds> mixed = {slots(1, 3, 3)[0], slots(1, 0, 3)[0]};
    EXPECT(even(mixed, 7, 16, w) == v({3, 3}), "mixed");
    EXPECT(wide(mixed, 7, 16, w).empty(), "mixed, wide");
    // Three sure slots with draft_max 3: 3 each of 16 rows (12 tokens in 50.5 ms) gives more in all than 2, 2 and 1
    // of 8 (8 in 36.7). The first two slots write 4 tokens in 50.5 ms against 3 in 36.7, but the slowest, the third,
    // 4 against 2.
    EXPECT(even(slots(3, 3, 3), 3, 16, w) == v({2, 2, 1}), "3 slots, draft_max 3");
    EXPECT(wide(slots(3, 3, 3), 3, 16, w) == v({3, 3, 3}), "3 slots, draft_max 3, wide");
    // The same choice from the third slot on: 2, 1 and 2, with the same estimates (each slot's tokens and the round's
    // time are means over the three starts).
    const SharedChoice from0 = choose_shared_drafts(slots(3, 3, 3), 3, 16, w, dr, 0);
    const SharedChoice from2 = choose_shared_drafts(slots(3, 3, 3), 3, 16, w, dr, 2);
    EXPECT(from2.even == v({2, 1, 2}) && from2.wide == v({3, 3, 3}), "3 slots from the third");
    EXPECT(std::fabs(from0.even_tokens - from2.even_tokens) < 1e-9 && std::fabs(from0.even_ms - from2.even_ms) < 1e-9,
           "3 slots from the third, estimates: %g %g", from2.even_tokens, from2.even_ms);
    // The choice does not hang on the slots' order: two slots that accept every draft and one that accepts none, last
    // or first: the two take 2 each of 8 rows and the third 1 (7 tokens in 36.7 ms), and no wide count.
    std::vector<DraftOdds> none_last = {slots(1, 3, 3)[0], slots(1, 3, 3)[0], slots(1, 0, 3)[0]};
    std::vector<DraftOdds> none_first = {slots(1, 0, 3)[0], slots(1, 3, 3)[0], slots(1, 3, 3)[0]};
    const SharedChoice nl = choose_shared_drafts(none_last, 3, 16, w, dr, 0);
    const SharedChoice nf = choose_shared_drafts(none_first, 3, 16, w, dr, 0);
    EXPECT(nl.even == v({2, 2, 1}) && nf.even == v({1, 2, 2}) && !nl.wide_ahead && !nf.wide_ahead,
           "order of the slots");
    // The same with the third slot accepting none: it is the slowest in both, at 1 token in 36.7 ms against 1 in
    // 50.5, so there is no wide count.
    std::vector<DraftOdds> two_sure = {slots(1, 3, 3)[0], slots(1, 3, 3)[0], slots(1, 0, 3)[0]};
    EXPECT(wide(two_sure, 3, 16, w).empty(), "3 slots, one accepting none, wide");
    // Dear wide windows: no wide count ahead, but the one with the most tokens a millisecond for the trial's checks,
    // with its estimates.
    RoundTimes dear = w;
    for (int i = 0; i < 4; i++) dear.add(12, 70, 0), dear.add(16, 80, 0);
    EXPECT(wide(slots(2, 3, 3), 7, 16, dear).empty(), "dear");
    const SharedChoice dc = choose_shared_drafts(slots(2, 3, 3), 7, 16, dear, dr);
    double dear_best = 0;
    for (uint32_t k = 4; k <= 7; k++) {
      const double ms = dear.ms(2 * k + 2) + dr.ms(2 * k + 2);
      dear_best = std::max(dear_best, (2.0 * k + 2) / ms);
    }
    EXPECT(!dc.wide.empty() && !dc.wide_ahead && std::fabs(dc.wide_tokens / dc.wide_ms - dear_best) < 1e-9 &&
               dc.even_ms > 0,
           "dear, for the checks: %zu %g %g", dc.wide.size(), dc.wide_tokens / dc.wide_ms, dear_best);
    // A step of 8 rows at most: the even split only.
    EXPECT(even(slots(2, 3, 3), 7, 8, w) == v({3, 3}) && wide(slots(2, 3, 3), 7, 8, w).empty(), "8 rows");
    EXPECT(even({}, 7, 16, w).empty() && wide({}, 7, 16, w).empty(), "no slots");
    // Where the cards take 12 rows at most: of the wide counts, the best that fits, 5 each (12 tokens in 50.5 ms);
    // where they take 8, none, before two widths are timed as after.
    auto up_to = [](uint32_t rows) {
      return [rows](const std::vector<uint32_t> &d) {
        uint32_t r = (uint32_t)d.size();
        for (uint32_t x : d) r += x;
        return r <= rows;
      };
    };
    const SharedChoice twelve = choose_shared_drafts(slots(2, 3, 3), 7, 16, w, dr, 0, up_to(12));
    EXPECT(twelve.even == v({3, 3}) && twelve.wide == v({5, 5}) && std::fabs(twelve.wide_tokens - 12) < 1e-6 &&
               std::fabs(twelve.wide_ms - 50.5) < 1e-6,
           "12 rows fit: %zu %g %g", twelve.wide.size(), twelve.wide_tokens, twelve.wide_ms);
    EXPECT(choose_shared_drafts(slots(2, 3, 3), 7, 16, w, dr, 0, up_to(16)).wide == v({7, 7}), "16 rows fit");
    EXPECT(choose_shared_drafts(slots(2, 3, 3), 7, 16, w, dr, 0, up_to(8)).wide.empty(), "8 rows fit");
    EXPECT(choose_shared_drafts(slots(3, 3, 3), 7, 16, first, dr, 0, up_to(12)).wide == v({3, 3, 3}),
           "no times, 12 rows fit");
    EXPECT(choose_shared_drafts(slots(3, 3, 3), 7, 16, first, dr, 0, up_to(8)).wide.empty(), "no times, 8 rows fit");
  }

  // The drafts of several slots a window holds: all where they fit; else the spare rows one at a time to each slot
  // with more drafts made, from slot first on, round after round.
  {
    using engine::window_drafts;
    EXPECT(window_drafts(v({2, 2, 1}), 8) == v({2, 2, 1}), "8 in 8");
    EXPECT(window_drafts(v({5, 5, 3}), 16) == v({5, 5, 3}), "16 in 16");
    // A round chosen for 16 rows in a window of 8: 2, 2 and 1 from the first, not 5 to the first and none to the
    // others.
    EXPECT(window_drafts(v({5, 5, 3}), 8) == v({2, 2, 1}), "16 in 8");
    EXPECT(window_drafts(v({5, 5, 3}), 8, 1) == v({1, 2, 2}), "16 in 8 from the second");
    EXPECT(window_drafts(v({5, 5, 3}), 8, 5) == v({2, 1, 2}), "first past the slots");
    // A slot that made fewer leaves its rows to the others, and no row is left empty.
    EXPECT(window_drafts(v({0, 7, 7}), 8) == v({0, 3, 2}), "one made none");
    EXPECT(window_drafts(v({1, 7, 7}), 8) == v({1, 2, 2}), "one made 1");
    EXPECT(window_drafts(v({1, 5, 1}), 8) == v({1, 3, 1}), "two made 1");
    EXPECT(window_drafts(std::vector<uint32_t>(8, 3), 8) == std::vector<uint32_t>(8, 0), "8 slots of 8 rows");
    EXPECT(window_drafts({}, 8).empty(), "no slots");
  }

  // The trial of the wide count against the even split: the arm whose estimate times its correction (what its rounds
  // gave over what was estimated for them, from kTrialPrior) is the higher, and every kTrialCheck-th choice the other
  // (every kTrialCheck / 2-th while it has fewer than kTrialRounds rounds).
  {
    auto choice = [](double wide_tokens, double wide_ms, double even_tokens, double even_ms, bool ahead = true) {
      SharedChoice c;
      c.even = {1, 1, 1}, c.wide = {3, 3, 3};
      c.wide_tokens = wide_tokens, c.wide_ms = wide_ms, c.even_tokens = even_tokens, c.even_ms = even_ms;
      c.wide_ahead = ahead;
      return c;
    };
    // Rounds that give wide_rate and even_rate tokens a millisecond, against estimates of 0.2 for both.
    auto run = [&](double wide_rate, double even_rate, uint32_t picks, bool ahead = true) {
      engine::RoundTrial tr;
      const SharedChoice c = choice(10, 50, 6, 30, ahead);
      uint32_t wides = 0;
      for (uint32_t i = 0; i < picks; i++) {
        const bool w = tr.wide(c);
        wides += w;
        tr.add_round(w, (w ? wide_rate : even_rate) * 30, 30, w ? 10 : 6, w ? 50 : 30);
      }
      return wides;
    };
    // Before any round: the even split where the estimates are level, the wide count where its estimate is 25%
    // higher (0.85 of it is 0.2125 against 0.2).
    engine::RoundTrial t1, t5;
    EXPECT(!t1.wide(choice(10, 50, 6, 30)) && t5.wide(choice(12.5, 50, 6, 30)), "prior");
    // A wide count that gives 0.25 against the even split's 0.2 takes every round but every 32nd once its correction
    // has passed the even split's, after 4 of its rounds (every 16th choice); one that gives 0.2 against 0.25 runs
    // every 16th round until it has kTrialRounds, then every 32nd.
    const uint32_t picks = 2000, faster = run(0.25, 0.2, picks), slower = run(0.2, 0.25, picks);
    EXPECT(faster >= picks - picks / engine::kTrialCheck - 5 * engine::kTrialCheck / 2, "faster wide: %u", faster);
    EXPECT(slower <= engine::kTrialRounds + picks / engine::kTrialCheck + 1, "slower wide: %u", slower);
    // A wide count not ahead by choose_shared_drafts' estimates runs on the checks alone, however well its rounds go:
    // every 16th choice until it has kTrialRounds rounds, then every 32nd.
    const uint32_t behind = run(0.25, 0.2, picks, false);
    EXPECT(behind >= picks / engine::kTrialCheck && behind <= engine::kTrialRounds + picks / engine::kTrialCheck + 1,
           "not ahead: %u", behind);
    // Corrections carry to other text: on text A the wide count gave 0.8 of its estimate (0.81 or so with the prior)
    // and the even split all of it. On text B the wide count's estimate is 0.4 tokens a ms and the even split's
    // 0.25: about 0.32 against 0.25, the wide count. On text C 0.26 against 0.25: about 0.21, the even split.
    engine::RoundTrial t3;
    for (uint32_t i = 0; i < engine::kTrialRounds; i++)
      t3.add_round(true, 8, 40, 10, 40), t3.add_round(false, 9, 50, 9, 50);
    EXPECT(t3.correction(true) > 0.8 && t3.correction(true) < 0.85 && std::fabs(t3.correction(false) - 1) < 1e-9,
           "corrections: %g %g", t3.correction(true), t3.correction(false));
    EXPECT(t3.wide(choice(20, 50, 10, 40)), "text B");
    EXPECT(!t3.wide(choice(13, 50, 10, 40)), "text C");
    // The draft layer's pass after a round counts in its arm's time: 4 prior rounds of 0.85 x 10 tokens in 50 ms
    // decayed by 15/16, then 10 tokens in 40 ms and 10 more ms, against the estimates' 47.5 tokens in 237.5 ms.
    engine::RoundTrial t2;
    t2.add_round(true, 10, 40, 10, 50), t2.add_time(true, 10);
    EXPECT(std::fabs(t2.correction(true) - 41.875 / 47.5) < 1e-9 && t2.correction(false) == 1, "draft time: %g",
           t2.correction(true));
    // Without estimates neither kind of probe trains the trial, and both share one attempt budget.
    engine::RoundTrial t4;
    SharedChoice cold;
    cold.even = {2, 2}, cold.wide = {3, 3}, cold.narrow = {1, 1};
    uint32_t attempts = 0;
    for (int i = 0; i < 65; i++) attempts += t4.warmup(cold) != cold.even;
    t4.add_round(true, 10, 40, 0, 0);
    EXPECT(t4.rounds(true) == 0 && attempts == engine::kColdProbes + 2, "cold probe count: %u", attempts);
  }

  // A round counts for the trial's choice only where every one of its slots holds drafts that choice shared out
  // (trial_arm). Choice 7 shared drafts out to three slots by the wide count.
  {
    const engine::TrialPick pick{1, 3, 12, 40, 7};
    EXPECT(engine::trial_arm(pick, {7, 7, 7}) == 1, "fresh pick");
    // The pick gone stale with the slot count unchanged: a slot's drafts since made by a lone round, or a slot that
    // finished replaced by one at its prompt's end (0 for both), or the drafts of a later choice.
    EXPECT(engine::trial_arm(pick, {7, 0, 7}) == -1, "drafts made otherwise");
    EXPECT(engine::trial_arm(pick, {7, 7, 8}) == -1 && engine::trial_arm(pick, {8, 8, 8}) == -1, "later choice");
    // A slot left, or joined.
    EXPECT(engine::trial_arm(pick, {7, 7}) == -1 && engine::trial_arm(pick, {7, 7, 7, 0}) == -1, "slots changed");
    // No trial, and the even split's arm.
    EXPECT(engine::trial_arm(engine::TrialPick{}, {0, 0}) == -1, "no trial");
    EXPECT(engine::trial_arm(engine::TrialPick{0, 2, 8, 30, 9}, {9, 9}) == 0, "even split");
  }

  std::printf("lookup_test: ok\n");
  return 0;
}
