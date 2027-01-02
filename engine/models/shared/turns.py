"""Shared chat-boundary checkpoint rule builder for prompt prefix caching."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from engine.scheduler import every_16k

if TYPE_CHECKING:
    from engine.scheduler import CheckpointRule

LONG_SYSTEM = 2048


def _matches(prompt: tuple[int, ...], seq: tuple[int, ...], start: int = 0) -> Iterator[int]:
    n = len(seq)
    if not n:
        return
    stop = len(prompt) - n + 1
    while start < stop:
        try:
            i = prompt.index(seq[0], start, stop)
        except ValueError:
            return
        if n == 1 or prompt[i : i + n] == seq:
            yield i
        start = i + 1


def boundary_checkpoint_rule(
    *,
    turn_markers: tuple[tuple[int, ...], ...],
    mark_after: bool = False,
    system_prefixes: tuple[tuple[int, ...], ...] = (),
    system_end: tuple[int, ...] = (),
    system_after: tuple[int, ...] = (),
    system_trailing: tuple[int, ...] = (),
    long_system: int = LONG_SYSTEM,
) -> CheckpointRule:
    """Build a checkpoint rule combining every_16k, turn boundaries, and long system prompts.

    When `mark_after` is False, each match of a sequence in `turn_markers` marks its start index.
    When True, it marks the index immediately after the match.
    If the prompt starts with a sequence in `system_prefixes` and contains `system_end`, the end is
    optionally advanced past `system_after` (e.g. a trailing newline) and/or `system_trailing`
    (e.g. a closing settings block), and kept when at least `long_system` tokens long.
    """

    def positions(prompt: tuple[int, ...]) -> list[tuple[int, bool]]:
        marks: dict[int, bool] = dict(every_16k(prompt))
        for seq in turn_markers:
            for i in _matches(prompt, seq):
                marks.setdefault(i + len(seq) if mark_after else i, False)
        if system_prefixes and system_end:
            prefix = next((p for p in system_prefixes if prompt[: len(p)] == p), None)
            if prefix is not None:
                idx = next(_matches(prompt, system_end, len(prefix)), -1)
                end = idx + len(system_end) if idx >= 0 else -1
                if end >= 0:
                    if system_after and prompt[end : end + len(system_after)] == system_after:
                        end += len(system_after)
                    if system_trailing:
                        trail = next(_matches(prompt, system_trailing, end), -1)
                        if trail >= 0:
                            end = trail + len(system_trailing)
                    if end >= long_system:
                        marks[end] = True
        return sorted((p, k) for p, k in marks.items() if 0 < p < len(prompt))

    return positions
