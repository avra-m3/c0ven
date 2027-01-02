#include "api/sampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine {

bool penalised(const engine_settings &s) {
  return s.penalty_last_n > 0 && (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
}

double uniform(uint64_t seed, uint32_t pos) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ull * (pos + 1ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static void check_logits(const std::vector<Candidate> &cand, uint32_t pos) {
  for (const Candidate &x : cand)
    if (!std::isfinite(x.logit)) throw std::runtime_error("non-finite candidate logit at pos " + std::to_string(pos));
}

static std::pair<int32_t, double> sample(const std::vector<Candidate> &cand, const engine_settings &s, uint32_t pos,
                                         const std::vector<int32_t> &hist, double *entropy = nullptr) {
  if (cand.empty()) return {kNoToken, 0.0};
  check_logits(cand, pos);
  std::vector<Candidate> adjusted;
  if (penalised(s)) {
    adjusted = cand;
    // A penalty can move a candidate below tokens the cards did not return; only the candidates are reordered.
    const auto w0 = hist.end() - (std::ptrdiff_t)std::min<size_t>(hist.size(), s.penalty_last_n);
    for (Candidate &x : adjusted) {
      const auto n = std::count(w0, hist.end(), x.token);
      if (n == 0) continue;
      x.logit = x.logit <= 0.0f ? x.logit * s.penalty_repeat : x.logit / s.penalty_repeat;
      x.logit -= (float)n * s.penalty_freq + s.penalty_present;
    }
    std::stable_sort(adjusted.begin(), adjusted.end(),
                     [](const Candidate &a, const Candidate &b) { return a.logit > b.logit; });
  }
  const auto &c = adjusted.empty() ? cand : adjusted;
  if (s.temperature <= 0.0f) {
    double sum = 0, weighted = 0;
    for (const Candidate &x : c) {
      const double delta = (double)x.logit - c[0].logit, w = std::exp(delta);
      sum += w;
      if (entropy) weighted += w * delta;
    }
    if (!std::isfinite(sum) || !(sum > 0.0))
      throw std::runtime_error("non-finite softmax sum at pos " + std::to_string(pos));
    if (entropy && adjusted.empty()) *entropy = std::log(sum) - weighted / sum;
    return {c[0].token, 1.0 / sum};
  }
  size_t k = s.top_k == 0 ? c.size() : std::min<size_t>(s.top_k, c.size());
  std::array<double, 64> local;
  std::vector<double> extra;
  if (k > local.size()) extra.resize(k);
  double *p = extra.empty() ? local.data() : extra.data();
  if (s.top_p > 0.0f && s.top_p < 1.0f) {  // on the logits before the temperature, as llama.cpp
    double sum = 0, acc = 0;
    for (size_t i = 0; i < k; i++) sum += p[i] = std::exp((double)c[i].logit - c[0].logit);
    for (size_t i = 0; i < k; i++) {
      acc += p[i] / sum;
      if (acc >= s.top_p) {
        k = i + 1;
        break;
      }
    }
  }
  if (s.min_p > 0.0f) {
    const double floor = (double)c[0].logit + std::log((double)s.min_p);
    size_t keep = 1;
    while (keep < k && c[keep].logit >= floor) keep++;
    k = keep;
  }
  // Temperature uses the float exponential; reusing the double top-p weights would change seeded picks.
  double sum = 0;
  for (size_t i = 0; i < k; i++) sum += p[i] = std::exp((c[i].logit - c[0].logit) / s.temperature);
  if (!std::isfinite(sum) || !(sum > 0.0))
    throw std::runtime_error("non-finite softmax sum at pos " + std::to_string(pos));
  double r = uniform(s.seed, pos) * sum;
  for (size_t i = 0; i < k; i++) {
    r -= p[i];
    if (r <= 0) return {c[i].token, p[i] / sum};
  }
  return {c[k - 1].token, p[k - 1] / sum};
}

std::pair<int32_t, double> sample_p(const std::vector<Candidate> &cand, const engine_settings &s, uint32_t pos,
                                    const std::vector<int32_t> &hist) {
  return sample(cand, s, pos, hist);
}

int32_t sample_token(const std::vector<Candidate> &cand, const engine_settings &s, uint32_t pos,
                     const std::vector<int32_t> &hist) {
  if (s.temperature <= 0 && !penalised(s)) {
    check_logits(cand, pos);
    return cand.empty() ? kNoToken : cand.front().token;
  }
  return sample(cand, s, pos, hist).first;
}

// Use the original candidates for the gap and entropy, even when the sampler stripped out the runner-up.
static double match_chance(const std::vector<Candidate> &c, double agreement, bool repeat, double entropy) {
  const double top = c.front().logit;
  const double gap = c.size() == 1 ? 6 : std::min(6.0, top - c[1].logit);
  if (entropy < 0) {
    double sum = 0, weighted = 0;
    for (const auto &candidate : c) {
      const double x = candidate.logit - top, weight = std::exp(x);
      sum += weight;
      weighted += weight * x;
    }
    entropy = std::log(sum) - weighted / sum;
  }
  const double score = 0.136 + 0.441 * gap - 1.008 * entropy - 2.464 * repeat + 0.739 * agreement;
  return 1 / (1 + std::exp(-score));
}

int32_t SampleProposals::pick(uint32_t request, uint32_t position, const std::vector<Candidate> &candidates) {
  if (request >= requests_.size() || candidates.empty()) throw std::invalid_argument("invalid proposal sampler input");
  DraftSampling &s = requests_[request];
  double entropy = -1;
  const bool score = s.agreement >= 0 || s.keep_stop;
  const auto [token, probability] = sample(candidates, s.settings, position, s.history, score ? &entropy : nullptr);
  if (!(probability >= min_probability_)) {
    if (s.keep_stop && s.count < s.confidence.size()) {
      // A sampled pick may not be the logit leader. Temper the leader's score with the pick's own probability.
      const double q = match_chance(candidates, s.agreement, token == s.previous, entropy);
      s.stopped = token;
      s.confidence[s.count] = probability;
      s.match[s.count] = std::sqrt(probability * q);
    }
    return kNoToken;
  }
  if (s.count < s.confidence.size()) {
    if (s.agreement >= 0) s.match[s.count] = match_chance(candidates, s.agreement, token == s.previous, entropy);
    s.previous = token;
    s.confidence[s.count++] = probability;
  }
  if (penalised(s.settings)) s.history.push_back(token);
  return token;
}

}  // namespace engine
