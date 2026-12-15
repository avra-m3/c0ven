// Level 1 (docs/TESTING.md): the ALCHEMIST_PREF_ON switch's parsing and its once-read cached value. No card.
#include <cstdlib>

#include "models/qwen4exp/alchemist/pref.h"
#include "tests/test_util.h"

int main() {
  using engine::alchemist_pref_parse;
  EXPECT(!alchemist_pref_parse(nullptr), "unset");
  EXPECT(!alchemist_pref_parse(""), "empty");
  EXPECT(!alchemist_pref_parse("0"), "0");
  EXPECT(alchemist_pref_parse("1"), "1");
  EXPECT(alchemist_pref_parse("yes"), "yes");
  const char *v = std::getenv("ALCHEMIST_PREF_ON");
  EXPECT(engine::alchemist_pref_on() == alchemist_pref_parse(v), "alchemist_pref_on disagrees with %s",
         v ? v : "unset");
  return 0;
}
