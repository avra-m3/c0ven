"""Nano DFlash 2: check target readouts and estimate per-card allocations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from engine.models.nemochonk.tensors import LAYER_PATTERN
from engine.models.shared.dflash import (
    STEP_ROWS,
    draft_vocab,
    draft_weight_bytes,
    read_dflash_geometry,
    read_dflash_shapes,
)

_WIDTH = 3072
_VOCAB = 262144
_TARGET: dict[str, object] = {
    "hidden_size": _WIDTH,
    "vocab_size": _VOCAB,
    "num_target_layers": len(LAYER_PATTERN),
    "dflash_config.tap_mode": "readout",
}


@dataclass(frozen=True, slots=True)
class DflashMemory:
    """Per-card bytes: loaded weights, one slot's ring, one captured target row and pass scratch."""

    weights: int
    ring: int
    capture_row: int
    scratch: int
    host: int = 0
    """Host bytes shared across all cards and slots."""

    resize: Callable[[int], DflashMemory] | None = field(default=None, compare=False, repr=False)
    """Recompute from the parsed geometry for a new final group width. No further file access."""
    codebooks: int = 0
    """Immutable selector tables included in host."""

    def working(self, prompt_chunk: int) -> int:
        """Capture and pass bytes given the maximum prompt rows in a chunk."""
        return self.capture_row * max(prompt_chunk, STEP_ROWS) + self.scratch


def dflash_memory(directory: Path, cards: int) -> DflashMemory:
    """Read Nano's DFlash 2 config and BF16 tensor headers. Return the sizes per rank of the final group.
    Raise ValueError for an incompatible drafter or card count, OSError on file access errors."""
    if cards not in (1, 2):
        raise ValueError("Nano DFlash 2 needs a final group of one or two cards")
    mapped = 4 * len(draft_vocab(directory, _VOCAB))
    geometry = read_dflash_geometry(directory, expected=_TARGET)
    if geometry.mask >= _VOCAB:
        raise ValueError(f"{directory}: mask_token_id exceeds the target vocabulary")
    for layer in geometry.targets:
        if layer != len(LAYER_PATTERN) and (layer > len(LAYER_PATTERN) or LAYER_PATTERN[layer] != "*"):
            raise ValueError(f"{directory}: no Nano readout at target_layer_ids entry {layer}")
    shapes = read_dflash_shapes(directory, expected=geometry.shapes())

    def size(cards: int) -> DflashMemory:
        geometry.check_cards(cards)
        # Logits and peer exchange, then the largest prompt tile (nemochonk/dflash.cpp).
        extra = STEP_ROWS * (4 * (_VOCAB // cards) + (8 * cards * _WIDTH if cards > 1 else 0))
        kv = 2 * (geometry.kv_heads // cards) * geometry.dim
        tile = 128 * (4 * max(_WIDTH, kv) + 2 * _WIDTH)
        return DflashMemory(
            resize=size,
            weights=mapped + sum(draft_weight_bytes(name, shape, cards) for name, shape in shapes.items()),
            host=mapped + geometry.selector_host_bytes,
            codebooks=geometry.codebook_bytes,
            ring=geometry.ring_bytes(cards, value_bytes=2),
            capture_row=2 * geometry.features,
            scratch=max(32 << 20, geometry.step_bytes(cards) + extra + tile),
        )

    return size(cards)
