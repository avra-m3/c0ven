// The host-only recorders have no second context or movable device backing.
#include <cstdlib>

#include "ze/ze.h"

namespace engine::ze {
bool List::can_send(const List &) const { std::abort(); }
bool List::copy_from(List &, void *, const void *, size_t) { std::abort(); }
std::vector<Runtime::Extent> Runtime::extents(void *, size_t) const { std::abort(); }
void Runtime::retire(const Extent &) { std::abort(); }
void Runtime::restore(Extent &) { std::abort(); }
}  // namespace engine::ze
