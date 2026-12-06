"""Flash-Next memory sizing, including its reference drafter for model-free runs."""

from collections.abc import Sequence

from engine.memory_plan import ModelMemory
from engine.models import qwen_family
from engine.models.qwen4exp.draft import COMMITTED, read_shapes
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import TensorTable
from engine.models.qwen_family import deltanet_state_bytes, ple_history_bytes

__all__ = ["deltanet_state_bytes", "model_memory", "ple_history_bytes"]

WORKING_BY_CARDS = {1: 1_342_177_280, 2: 1_889_785_610}
"""*Estimate*: what the core holds on each card with no context and no KV pool, past its reserve, by the number of
cards, from the fit in MEASUREMENTS.md. The two are measured, not computed: no rule from one to the other held."""


def model_memory(
    table: TensorTable,
    cards: int = 2,
    draft_shapes: dict[str, tuple[int, ...]] | None = None,
    *,
    card_vram: Sequence[int] = (),
    widths: Sequence[int] = (),
) -> ModelMemory:
    """The sizes on 1..MAX_CARDS cards. One or two cards in a single group hold every layer; more cards (or an
    ENGINE_GROUPS override) split layers into asymmetric groups of width 1 or 2. draft_shapes: the drafter's tensor
    shapes (draft.read_shapes), empty for no drafter; None: the committed MTP layer's, for the mock and the
    reference."""
    shapes = draft_shapes if draft_shapes is not None else read_shapes(COMMITTED)
    return qwen_family.model_memory(
        table, cards, shapes, split_of, WORKING_BY_CARDS, card_vram=card_vram, widths=widths
    )
