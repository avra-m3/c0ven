"""Flash-Next memory sizing, including its reference drafter for model-free runs."""

from collections.abc import Sequence
from dataclasses import replace

from engine.memory_plan import ModelMemory
from engine.models import qwen_family
from engine.models.qwen4exp.draft import COMMITTED, read_shapes
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import TensorTable
from engine.models.qwen_family import deltanet_state_bytes, ple_history_bytes

__all__ = ["deltanet_state_bytes", "model_memory", "ple_history_bytes"]

WORKING_BY_CARDS = {1: 1_679_810_560, 2: 1_386_120_970}
"""*Estimate*: fixed working bytes per card past its reserve and native weights, by card count
(docs/measurements/MEASUREMENTS.md#2026-12-06-qwen-weight-fit)."""


def model_memory(
    table: TensorTable,
    cards: int = 2,
    draft_shapes: dict[str, tuple[int, ...]] | None = None,
    *,
    card_vram: Sequence[int] = (),
    widths: Sequence[int] = (),
    devices: tuple[tuple[int, ...], ...] = (),
    equal: bool = False,
    spread_keys: bool = False,
    mtp_expert_bytes: tuple[int, int] | None = None,
) -> ModelMemory:
    """The sizes on 1..MAX_CARDS cards. One or two cards in a single group hold every layer; more cards (or an
    ENGINE_GROUPS override) split layers into asymmetric groups of width 1 or 2. draft_shapes: the drafter's tensor
    shapes (draft.read_shapes), empty for no drafter; None: the committed MTP layer's, for the mock and the
    reference. equal forces symmetric widths; spread_keys also skews recurrent work on an uneven pair."""
    shapes = draft_shapes if draft_shapes is not None else read_shapes(COMMITTED)
    memory = qwen_family.model_memory(
        table,
        cards,
        shapes,
        split_of,
        WORKING_BY_CARDS,
        card_vram=card_vram,
        widths=widths,
        devices=devices,
        equal=equal,
        spread_keys=spread_keys,
        mtp_expert_bytes=mtp_expert_bytes,
    )
    # The native prompt path needs one 64-token tile. The indexer reads blocks of four tokens.
    return replace(memory, min_context=64, context_multiple=4)
