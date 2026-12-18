// Paired regular lists. A round owns two sender events until both lists finish.
#pragma once

#include "ze/library.h"

namespace engine::nemochonk {

class Pair {
  ze::Library &lib_;
  ze::EventPool events_;
  ze::List first_, second_;

 public:
  Pair(ze::Runtime &rt, ze::Library &lib, uint32_t rounds)
      : lib_(lib), events_(rt, 2 * rounds), first_(rt, 0, ze::List::regular, false, false),
        second_(rt, 1, ze::List::regular, false, false) {}

  ze::List &list(uint32_t c) { return c ? second_ : first_; }
  ze::EventPool &events() { return events_; }
  void begin() {
    first_.reset_list();
    second_.reset_list();
  }
  void close() {
    first_.close();
    second_.close();
  }
  void submit() {
    close();
    ze::submit_step(&events_, 2, [&](uint32_t c) -> ze::List & { return list(c); });
  }
  void wait() {
    ze::wait_step(2, [&](uint32_t c) -> ze::List & { return list(c); });
  }
  void run() {
    submit();
    wait();
  }
  void exchange(uint32_t c, uint32_t round, void *peer_dst, const void *src, size_t bytes) {
    ze::Exchange transfer{list(c), &events_, round * 2};
    transfer.send(peer_dst, src, bytes);
    transfer.wait_peer();
  }
  void reduce(uint32_t c, uint32_t round, float *local, float *remote, float *peer_remote, uint16_t *out,
              uint32_t elements) {
    exchange(c, round, peer_remote, local, elements * sizeof(float));
    list(c).launch(lib_.get(c, "common", "sum_pair_bf16"), {c ? remote : local, c ? local : remote, out},
                   elements / 64, 1, 1, 64);
  }
};

}  // namespace engine::nemochonk
