// Prompt list selection must distinguish the same bucket before, during and after the index tile interval.
#include "models/qwen4/index_tile.h"

using namespace engine::qwen4::detail;

static_assert(index_tile(true, 524288, 254999, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(true, 524288, 255000, 64, 64, 1) == IndexTile::large);
static_assert(index_tile(true, 524288, 385023, 64, 64, 1) == IndexTile::large);
static_assert(index_tile(true, 524288, 385024, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(true, 344064, 255000, 64, 64, 1) == IndexTile::small);
static_assert(index_tile(true, 344065, 255000, 64, 64, 1) == IndexTile::large);
static_assert(index_tile(true, 286720, 255000, 256, 256, 1) == IndexTile::small);
static_assert(index_tile(true, 286721, 255000, 256, 256, 1) == IndexTile::large);
static_assert(index_tile(true, 1048576, 255000, 4352, 4352, 1) == IndexTile::large);
static_assert(index_tile(true, 1048577, 255000, 4352, 4352, 1) == IndexTile::stock);
static_assert(index_tile(false, 262144, 255000, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 96, 128, 1) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 256, 256, 2) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 4416, 4416, 1) == IndexTile::stock);
static_assert(prompt_key(64, 1, IndexTile::small) != prompt_key(64, 1, IndexTile::stock));
static_assert(prompt_key(64, 1, IndexTile::large) != prompt_key(64, 1, IndexTile::stock));

int main() {}
