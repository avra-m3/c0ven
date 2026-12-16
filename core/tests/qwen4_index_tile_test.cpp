// A full run may switch lists without changing the prompt bucket.
#include "models/qwen4/index_tile.h"

using namespace engine::qwen4::detail;

static_assert(index_tile(true, 524288, 8191, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(true, 8192, 8192, 64, 64, 1) == IndexTile::banded);
static_assert(index_tile(true, 262144, 255000, 64, 64, 1) == IndexTile::banded);
static_assert(index_tile(true, 524288, 385024, 256, 256, 1) == IndexTile::banded);
static_assert(index_tile(true, 1048576, 1048576, 4352, 4352, 1) == IndexTile::banded);
static_assert(index_tile(true, 1048577, 255000, 4352, 4352, 1) == IndexTile::stock);
static_assert(index_tile(true, 262144, 262145, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(false, 262144, 255000, 64, 64, 1) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 96, 128, 1) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 256, 256, 2) == IndexTile::stock);
static_assert(index_tile(true, 262144, 255000, 4416, 4416, 1) == IndexTile::stock);
static_assert(prompt_key(64, 1, IndexTile::banded) != prompt_key(64, 1, IndexTile::stock));

int main() {}
