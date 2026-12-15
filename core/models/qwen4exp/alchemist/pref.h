// The Alchemist path switch, read once and cached: unset, empty or "0" leaves the upstream path; any other value is on.
#pragma once

#include <cstdlib>
#include <cstring>

namespace engine {

inline bool alchemist_pref_parse(const char *v) {
  return v && *v && std::strcmp(v, "0") != 0;
}

inline const bool kAlchemistPrefOn = alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));

inline bool alchemist_pref_on() { return kAlchemistPrefOn; }

}  // namespace engine
