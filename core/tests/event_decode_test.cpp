// Host-only ordering, schedule, and failure checks for single-submission host-event decode lists.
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
  {
    engine::model_ops::EventDecodeSchedule decode;
    decode.add(0, false, true, 2);   // events: ready=0, done=1
    decode.add(1, true, true, 2);    // kv: ready=2..3, done=4; experts: ready=5, done=6
    decode.add(2, false, false, 2);  // none
    decode.add(3, true, false, 1);   // kv: ready=7, done=8
    decode.add(4, false, true, 1);   // experts: ready=9, done=10
    auto check = [](bool ok, const char *msg) {
      if (!ok) throw std::logic_error(msg);
    };
    check(decode.size() == 11, "total event count");
    const auto first = decode.group(true, 0, 1), later = decode.group(true, 1, 4);
    check(first.size() == 1 && !first[0].kv && first[0].ready == 0 && first[0].done == 1, "first group");
    check(later.size() == 3 && later[0].kv && later[0].layer == 1 && later[0].ready == 2 && later[0].done == 4 &&
              !later[1].kv && later[1].layer == 1 && later[1].ready == 5 && later[1].done == 6 &&
              later[2].kv && later[2].layer == 3 && later[2].ready == 7 && later[2].done == 8,
          "group must service staged KV before experts with per-rank KV ready events");
    const auto claimed = decode.group(false, 1, 4);
    check(claimed.size() == 1 && claimed[0].ready == later[1].ready && claimed[0].done == later[1].done,
          "claims skip only KV stages and keep expert event IDs");
    check(decode.group(false, 2, 4).empty(), "resident group should need no host work");
  }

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
  return 0;
}
