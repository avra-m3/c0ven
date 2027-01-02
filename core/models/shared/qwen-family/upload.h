// Schedule each card's immediate uploads before waiting for any of them.
#pragma once

#include "models/shared/transfer.h"

namespace engine::qwen_family {

void upload_all(const auto &cards, auto issue) {
  shared::transfer_all(cards.size(), [&] {
    for (const auto &card : cards) issue(card);
  }, [&](size_t rank) { cards[rank]->up->synchronize(); });
}

}  // namespace engine::qwen_family
