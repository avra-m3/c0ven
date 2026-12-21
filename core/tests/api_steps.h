#pragma once

#include "engine_api.h"

/* Return the index of the first unexpected completion, or count if the whole batch is valid. */
static inline uint32_t retire_steps(const engine_event *events, uint32_t count, uint32_t *last, uint32_t *queued) {
  for (uint32_t i = 0; i < count; i++) {
    if (events[i].kind != ENGINE_EVENT_STEP) continue;
    if (!*queued || events[i].value != *last + 1) return i;
    *last = events[i].value;
    --*queued;
  }
  return count;
}
