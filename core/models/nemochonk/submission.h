// Submit the Nano lists before feeding any host waits.
#pragma once

#include "ze/ze.h"

namespace engine::nemochonk {

template <class ListAt>
void drain_lists(uint32_t cards, ListAt at) {
  try {
    ze::wait_step(cards, at);
  } catch (...) {
    ze::mark_stuck();
    throw;
  }
}

// cancel releases host waits on the submitted prefix. Only missing senders
// need host signals: a submitted sender still owns its exchange events.
template <class ListAt, class Feed, class Cancel>
void submit_lists(const ze::EventPool *events, uint32_t cards, ListAt at, Feed feed, Cancel cancel) {
  if (events)
    for (uint32_t i = 0; i < events->size(); ++i) ZE_CHECK(zeEventHostReset((*events)[i]));
  uint32_t submitted = 0;
  try {
    for (; submitted < cards; ++submitted) at(submitted).execute();
    feed();
  } catch (...) {
    if (submitted && !ze::queue_stuck()) {
      try {
        bool ok = cancel(submitted);
        if (events && submitted < cards)
          for (uint32_t i = 0; i < events->size(); ++i)
            if (i % cards >= submitted && zeEventHostSignal((*events)[i]) != ZE_RESULT_SUCCESS) ok = false;
        if (ok) ze::wait_step(submitted, at);
        else ze::mark_stuck();
      } catch (...) {
        ze::mark_stuck();
      }
    }
    throw;
  }
}

}  // namespace engine::nemochonk
