"""Flash-Next memory sizing, including its reference drafter for model-free runs."""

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
    table: TensorTable, cards: int = 2, draft_shapes: dict[str, tuple[int, ...]] | None = None
) -> ModelMemory:
    """The sizes on one card or each of two: one card holds every weight and every head whole. draft_shapes: the
    drafter's tensor shapes (draft.read_shapes), empty for no drafter; None: the committed MTP layer's, for the mock
    and the reference."""
    shapes = draft_shapes if draft_shapes is not None else read_shapes(COMMITTED)
    return qwen_family.model_memory(table, cards, shapes, split_of, WORKING_BY_CARDS)
