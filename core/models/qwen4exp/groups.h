// Forward layer group planning into engine::qwen4exp.
#pragma once

#include "models/shared/groups.h"

namespace engine::qwen4exp {

using shared::checkpoint_layout_of;
using shared::default_group_widths;
using shared::Group;
using shared::page_classes_of;
using shared::parse_group_widths;
using shared::plan_groups;

}  // namespace engine::qwen4exp
