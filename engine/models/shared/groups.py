"""Shared one- and two-card layer groups. The native planner also accounts for peer access."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

from engine.api.abi import MAX_CARDS


@dataclass(frozen=True, slots=True)
class Group:
    """One tensor-parallel group of 1 or 2 cards holding contiguous layers [l0, l1)."""

    g: int
    w: int
    devs: tuple[int, ...]
    l0: int
    l1: int


def default_group_widths(cards: int) -> tuple[int, ...]:
    """Pairs of 2 plus at most one single of 1."""
    pairs, single = divmod(max(cards, 0), 2)
    return (2,) * pairs + (1,) * single


def parse_group_widths(spec: str, cards: int) -> tuple[int, ...]:
    """Parse ENGINE_GROUPS (e.g. '2,1' or '1,1') into widths of 1 or 2 summing to cards."""
    if not spec:
        return ()
    out: list[int] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part or not part.isdigit():
            raise ValueError(f'ENGINE_GROUPS: bad width in "{spec}"')
        w = int(part)
        if w not in (1, 2):
            raise ValueError(f"ENGINE_GROUPS: width {w} is not 1 or 2")
        out.append(w)
    if sum(out) != cards:
        raise ValueError(f'ENGINE_GROUPS="{spec}" sums to {sum(out)}, not {cards} cards')
    return tuple(out)


def configured_group_widths(cards: int) -> tuple[int, ...]:
    """Return ENGINE_GROUPS or consecutive pairs and a possible single. Raise ValueError for invalid overrides."""
    return parse_group_widths(os.environ.get("ENGINE_GROUPS", ""), cards) or default_group_widths(cards)


def _best_pairs(cards: int, need: int, mem: Sequence[int]) -> list[tuple[int, int]]:
    """Exact search for `need` disjoint pairs minimizing total within-pair VRAM difference."""
    best_imb: int | None = None
    best: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []

    def search(free: tuple[int, ...], imbalance: int) -> None:
        nonlocal best_imb, best
        if best_imb is not None and imbalance >= best_imb:
            return
        remaining = need - len(cur)
        if not remaining:
            best_imb, best = imbalance, cur.copy()
            return
        if len(free) < 2 * remaining:
            return
        # Pair the lowest free card before leaving it single. The first tie wins.
        a, rest = free[0], free[1:]
        for i, b in enumerate(rest):
            cur.append((a, b))
            search(rest[:i] + rest[i + 1 :], imbalance + abs(mem[a] - mem[b]))
            cur.pop()
        if len(free) > 2 * remaining:
            search(rest, imbalance)

    search(tuple(range(cards)), 0)
    return best


def plan_groups(
    cards: int,
    vram: Sequence[int],
    nlayers: int,
    head_draft_bytes: int = 0,
    widths: Sequence[int] = (),
) -> tuple[Group, ...]:
    """Partition nlayers by the minimum VRAM (bytes) per rank times each group width.

    vram has cards entries or is empty for equal cards. Deduct head_draft_bytes from the final group.
    widths overrides ENGINE_GROUPS. With neither, use pairs then a single. Raise ValueError for bad
    widths, cards outside 1..MAX_CARDS or fewer layers than groups.
    """
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"plan_groups: card count {cards} out of range 1..{MAX_CARDS}")
    ws = tuple(widths) or configured_group_widths(cards)
    if any(w not in (1, 2) for w in ws):
        raise ValueError("plan_groups: group width must be 1 or 2")
    if sum(ws) != cards:
        raise ValueError("plan_groups: widths do not sum to cards")
    if nlayers < len(ws):
        raise ValueError("plan_groups: fewer layers than groups")

    have_mem = len(vram) >= cards and all(vram[i] > 0 for i in range(cards))
    mem = [vram[i] for i in range(cards)] if have_mem else [1] * cards

    pairs = _best_pairs(cards, ws.count(2), mem)
    used = {d for pair in pairs for d in pair}
    singles = ((i,) for i in range(cards) if i not in used)
    paired = iter(pairs)
    devs_by_g = [next(paired) if w == 2 else next(singles) for w in ws]

    ng = len(ws)
    weights = [len(devs) * min(mem[d] for d in devs) for devs in devs_by_g]
    if have_mem and head_draft_bytes > 0 and ng > 1:
        last = weights[-1]
        weights[-1] = last - head_draft_bytes if last > head_draft_bytes else max(1, last // 4)
    total_w = sum(weights)

    counts: list[int] = []
    rems: list[int] = []
    for weight in weights:
        count, rem = divmod(nlayers * weight, total_w)
        counts.append(max(count, 1))
        rems.append(rem if count else 0)
    assigned = sum(counts)
    while assigned < nlayers:
        pick = max(range(ng), key=rems.__getitem__)
        counts[pick] += 1
        rems[pick] = 0
        assigned += 1
    while assigned > nlayers:
        candidates = [g for g in range(ng) if counts[g] > 1]
        pick = min(candidates, key=rems.__getitem__)
        counts[pick] -= 1
        rems[pick] = total_w
        assigned -= 1

    groups: list[Group] = []
    cur_l = 0
    for g in range(ng):
        groups.append(Group(g=g, w=ws[g], devs=devs_by_g[g], l0=cur_l, l1=cur_l + counts[g]))
        cur_l += counts[g]
    return tuple(groups)


def page_classes_of(groups: Sequence[Group]) -> int:
    """Maximum group width (1 or 2): the KV page pool's class count."""
    return max((grp.w for grp in groups), default=1)


def group_of_card(groups: tuple[Group, ...], cards: int) -> list[Group]:
    """Return each card's group in device order. groups must partition range(cards)."""
    by_dev: list[Group | None] = [None] * cards
    for grp in groups:
        for d in grp.devs:
            by_dev[d] = grp
    return [grp for grp in by_dev if grp is not None]
