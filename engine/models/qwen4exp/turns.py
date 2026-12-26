"""Where qwen4exp's prompts are checkpointed (ADR-0017, item 6), found from the rendered tokens.

- At the start of each assistant turn: before `<|im_start|>assistant`. The last one is the generation prompt, so
  the next request of the same conversation resumes from it.
- Every 16K prompt tokens.
- At the end of a system message of 2,048 tokens or more, after its `<|im_end|>\n`. That one is kept.

The chat template puts the effort sentence and the tool list first (spec/MODEL_IO.md, section 4.3), so these
positions are per pair of effort and tools, as ADR-0017 says.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from engine.models.shared.turns import LONG_SYSTEM, boundary_checkpoint_rule

if TYPE_CHECKING:
    from engine.models.qwen4exp.tensors import TensorTable
    from engine.scheduler import CheckpointRule

__all__ = ["LONG_SYSTEM", "ChatTokens", "checkpoint_rule"]


@dataclass(frozen=True, slots=True)
class ChatTokens:
    """The ids the rule looks for, the model file's."""

    im_start: int
    im_end: int
    system: int
    assistant: int
    newline: int

    @classmethod
    def of(cls, table: TensorTable) -> ChatTokens:
        return cls(*(table.token_id(t) for t in ("<|im_start|>", "<|im_end|>", "system", "assistant", "Ċ")))


def checkpoint_rule(chat: ChatTokens) -> CheckpointRule:
    """The checkpoint positions of a prompt of the file whose tokens `chat` holds: (position, kept) pairs."""
    return boundary_checkpoint_rule(
        turn_markers=((chat.im_start, chat.assistant),),
        mark_after=False,
        system_prefixes=((chat.im_start, chat.system),),
        system_end=(chat.im_end,),
        system_after=(chat.newline,),
        long_system=LONG_SYSTEM,
    )
