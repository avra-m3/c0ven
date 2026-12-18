// Host-only ordering and failure checks for the lists that wait on CPU experts.
#include <stdexcept>
#include <string>
#include <vector>

#include "models/shared/event_decode.h"

namespace {

struct Harness {
  std::vector<std::string> calls;
  std::string fail, fail_cleanup;
  bool stuck = false;

  void call(const std::string &what) {
    calls.push_back(what);
    if (what == fail || (fail.empty() && what == fail_cleanup)) {
      fail.clear();
      throw std::runtime_error(what);
    }
  }

  void run(uint32_t first = 0, uint32_t end = 3) {
    engine::model_ops::run_event_decode(
        2, first, end, [&](uint32_t c) { call("submit" + std::to_string(c)); },
        [&](uint32_t c) { call("drain" + std::to_string(c)); },
        [&] { call("gather"); }, [&] { call("ngram"); },
        [&](uint32_t mi) {
          if (fail == "timeout") {
            stuck = true;
            call("timeout");
          }
          call("wait" + std::to_string(mi));
        },
        [&](uint32_t mi) { call("compute" + std::to_string(mi)); },
        [&](uint32_t mi) { call("signal" + std::to_string(mi)); },
        [&] { return stuck; }, [&] { stuck = true; });
  }

  void check_failure(const std::string &where, bool expect_stuck, const std::vector<std::string> &cleanup,
                     const std::string &second = "") {
    fail = where;
    fail_cleanup = second;
    try {
      run();
    } catch (const std::runtime_error &e) {
      if (where != e.what() || stuck != expect_stuck) throw;
      auto it = calls.begin();
      while (it != calls.end() && *it != where) ++it;
      if (it == calls.end() || std::vector<std::string>(it + 1, calls.end()) != cleanup)
        throw std::logic_error("wrong cleanup after " + where);
      return;
    }
    throw std::logic_error("lost failure at " + where);
  }
};

}  // namespace

int main() {
  Harness h;
  h.run(0, 0);
  h.run(1, 3);
  if (h.stuck || h.calls != std::vector<std::string>{
          "submit1", "submit0", "gather", "ngram", "drain0", "drain1",
          "submit1", "submit0", "gather", "ngram", "wait1", "compute1", "signal1",
          "wait2", "compute2", "signal2", "drain0", "drain1"})
    throw std::logic_error("unexpected submission or handoff order");

  Harness{}.check_failure("submit1", false, {});
  Harness{}.check_failure("submit0", true, {});
  Harness{}.check_failure("gather", false, {"ngram", "signal0", "signal1", "signal2", "drain0", "drain1"});
  Harness{}.check_failure("ngram", true, {"ngram"}, "ngram");
  Harness{}.check_failure("wait1", false, {"signal1", "signal2", "drain0", "drain1"});
  Harness{}.check_failure("compute1", false, {"signal1", "signal2", "drain0", "drain1"});
  Harness{}.check_failure("signal1", false, {"signal1", "signal2", "drain0", "drain1"});
  Harness{}.check_failure("signal1", true, {"signal1"}, "signal1");
  Harness{}.check_failure("compute2", true, {"signal2", "drain0"}, "drain0");
  Harness{}.check_failure("timeout", true, {});
}
