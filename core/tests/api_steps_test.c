/* The last token can arrive before either of the two queued plans reports completion. */
#include <stdio.h>

#include "api_steps.h"

int main(void) {
  const engine_event tail[] = {{ENGINE_EVENT_TOKEN, 0, 42, 67},
                               {ENGINE_EVENT_DONE, 0, 42, ENGINE_DONE_LENGTH},
                               {ENGINE_EVENT_STEP, 0, -1, 73},
                               {ENGINE_EVENT_STEP, 0, -1, 74}};
  for (uint32_t split = 0; split <= 4; split++) {
    uint32_t last = 72, queued = 2;
    if (retire_steps(tail, split, &last, &queued) != split ||
        queued != (split <= 2 ? 2 : 4 - split) ||
        retire_steps(tail + split, 4 - split, &last, &queued) != 4 - split || last != 74 || queued != 0) {
      fprintf(stderr, "split at %u: last %u, queued %u\n", split, last, queued);
      return 1;
    }
  }

  /* A duplicate in place of a missing step has the right count. An extra step can have the right number. */
  const engine_event invalid[] = {{ENGINE_EVENT_STEP, 0, -1, 72},
                                  {ENGINE_EVENT_STEP, 0, -1, 74},
                                  {ENGINE_EVENT_STEP, 0, -1, 73}};
  for (uint32_t i = 0; i < 3; i++) {
    uint32_t last = 72, queued = i == 2 ? 0 : 1;
    if (retire_steps(&invalid[i], 1, &last, &queued) != 0) {
      fprintf(stderr, "accepted unexpected STEP %u\n", invalid[i].value);
      return 1;
    }
  }
  return 0;
}
