// Teacher-forced next-token scores and the C0KLDUMP file format. Independent of the model and the device.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace test::kl {

constexpr uint32_t kTop = 1024;
struct Format {
  uint32_t version, vocab;
  std::string_view revision;  // empty for version 1
};

inline constexpr Format kFlash{1, 248320, ""};
inline constexpr Format kQwen4{2, 248320, "849378c8db0d4537b7c6731738147378729d8920"};
inline constexpr Format kNano{2, 262144, "734979ee6f2e51b194a223139ce58b00f7a6dde2"};

struct SetRow {
  std::string id;
  std::vector<int32_t> tokens;
};

struct Scored {
  int32_t target;
  float logp;
  std::vector<int32_t> ids;
  std::vector<float> lps;
};

struct Seg {
  uint32_t first = 0;  // absolute position of the first input token whose successor is scored
  std::vector<int32_t> target, ids;
  std::vector<float> logp, lps;
  size_t n() const { return target.size(); }
  const int32_t *id(size_t i) const { return ids.data() + i * kTop; }
  const float *lp(size_t i) const { return lps.data() + i * kTop; }
  void append(const Scored &row);
};
using Dump = std::vector<Seg>;

struct Stats {
  uint64_t n = 0, top1 = 0;
  double nll_b = 0, nll_t = 0, mass = 0, bounded = 0;
  std::vector<double> kls;
  void add(const Seg &base, size_t bi, const Seg &test, size_t ti);
  double mean_kl() const;
  double p99_kl() const;
  void print(const std::string &name) const;
};

std::vector<SetRow> read_set(const std::string &path, Format format);
Dump read_dump(const std::string &path, Format format);
void write_dump(const std::string &path, const Dump &dump, Format format);
Scored score_position(std::span<const float> logits, int32_t target, std::vector<int32_t> &order,
                      int32_t sampled_top, size_t position);
// With a set, require every target and a complete suffix. Without one, allow any window held in the base.
Stats compare(const Dump &base, const Dump &test, const std::vector<SetRow> &set = {});
int ab(const Dump &base, const Dump &before, const Dump &after, const std::vector<SetRow> &set = {});

}  // namespace test::kl
