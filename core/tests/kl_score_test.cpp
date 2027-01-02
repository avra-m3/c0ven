// Dump integrity and paired scoring without a checkpoint or a card.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

#include "kl_score.h"

namespace {

using namespace test::kl;

void check(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

void rejects(auto run) {
  try {
    run();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("accepted invalid score data");
}

void test_dump(const std::string &path) {
  std::vector<float> logits(kTop, -2.0f);
  logits[2] = logits[4] = 1.0f;
  std::vector<int32_t> order(kTop);
  const auto row = score_position(logits, 3, order, 2, 0);
  check(row.ids[0] == 2 && row.ids[1] == 4, "top tie");
  rejects([&] { score_position(logits, -1, order, 2, 0); });
  rejects([&] { score_position(logits, 3, order, 4, 0); });
  logits.back() = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { score_position(logits, 3, order, 2, 0); });

  Dump base(1), suffix(1);
  base[0].append(row);
  suffix[0].first = 1;
  for (int i = 0; i < 2; ++i) {
    base[0].append(row);
    suffix[0].append(row);
  }
  const std::vector<SetRow> set{{"example", {1, 3, 3, 3}}};
  for (Format format : {kFlash, kQwen4, kNano}) {
    write_dump(path, suffix, format);
    const Dump copy = read_dump(path, format);
    const auto stats = compare(base, copy, set);
    check(stats.n == 2 && stats.top1 == 2 && stats.mean_kl() == 0 && stats.p99_kl() == 0, "suffix scores");
    check(ab(base, suffix, copy, set) == 0, "paired positions");
    rejects([&] { read_dump(path, format.revision == kNano.revision ? kQwen4 : kNano); });
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    rejects([&] { read_dump(path, format); });
  }
  write_dump(path, suffix, kFlash);
  std::ofstream(path, std::ios::binary | std::ios::app).put('!');
  rejects([&] { read_dump(path, kFlash); });
  auto bad = suffix;
  bad[0].first = 0;
  rejects([&] { compare(base, bad, set); });
  rejects([&] { ab(base, suffix, bad); });
  bad = suffix;
  bad[0].target[1] = 2;
  rejects([&] { compare(base, bad); });
  bad[0].logp[1] = std::numeric_limits<float>::infinity();
  rejects([&] { write_dump(path, bad, kQwen4); });
  bad = suffix;
  bad[0].ids[1] = bad[0].ids[0];
  rejects([&] { write_dump(path, bad, kFlash); });
  std::ofstream(path) << R"({"id":"sample","tokens":[0,1,-2]})";
  rejects([&] { read_set(path, kNano); });
}

}  // namespace

int main() {
  char path[] = "/tmp/kl-score-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) return 1;
  close(fd);
  try {
    test_dump(path);
    std::remove(path);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    std::remove(path);
    return 1;
  }
}
