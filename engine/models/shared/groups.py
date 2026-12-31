"""Shared one- and two-card layer groups. The native planner also accounts for peer access."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from engine.api.abi import MAX_CARDS
from engine.api.interface import Rank
from engine.memory_plan import PlanError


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


def best_pairs(cards: int, need: int, cost: Callable[[int, int], tuple[int, int, int, int]]) -> list[tuple[int, int]]:
    """Minimize summed edge costs lexicographically over need disjoint pairs. First tie wins."""
    best_cost: tuple[int, ...] | None = None
    best: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []

    def search(free: tuple[int, ...]) -> None:
        nonlocal best_cost, best
        remaining = need - len(cur)
        if not remaining:
            value = tuple(sum(parts) for parts in zip(*(cost(a, b) for a, b in cur), strict=True))
            if best_cost is None or value < best_cost:
                best_cost, best = value, cur.copy()
            return
        if len(free) < 2 * remaining:
            return
        a, rest = free[0], free[1:]
        for i, b in enumerate(rest):
            cur.append((a, b))
            search(rest[:i] + rest[i + 1 :])
            cur.pop()
        if len(free) > 2 * remaining:
            search(rest)

    search(tuple(range(cards)))
    return best


def plan_groups(
    cards: int,
    vram: Sequence[int],
    nlayers: int,
    head_draft_bytes: int = 0,
    widths: Sequence[int] = (),
    *,
    devices: tuple[tuple[int, ...], ...] = (),
) -> tuple[Group, ...]:
    """Partition nlayers by the sum of the cards' memory budgets in each group.

    vram has cards entries or is empty for equal cards. Deduct head_draft_bytes from the final group.
    devices pins ordered groups of indices. Otherwise widths overrides ENGINE_GROUPS, defaulting to pairs then a single.
    Raise ValueError for bad widths, cards outside 1..MAX_CARDS or fewer layers than groups.
    """
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"plan_groups: card count {cards} out of range 1..{MAX_CARDS}")
    if devices and (
        sorted(i for g in devices for i in g) != list(range(cards)) or any(tuple(sorted(g)) != g for g in devices)
    ):
        raise ValueError("groups must partition the selected devices in rank order")
    ws = tuple(map(len, devices)) or tuple(widths) or configured_group_widths(cards)
    if any(w not in (1, 2) for w in ws):
        raise ValueError("plan_groups: group width must be 1 or 2")
    if sum(ws) != cards:
        raise ValueError("plan_groups: widths do not sum to cards")
    if nlayers < len(ws):
        raise ValueError("plan_groups: fewer layers than groups")

    have_mem = len(vram) >= cards and all(vram[i] > 0 for i in range(cards))
    mem = [vram[i] for i in range(cards)] if have_mem else [1] * cards

    if devices:
        devs_by_g = list(devices)
    else:
        pairs = best_pairs(cards, ws.count(2), lambda a, b: (0, abs(mem[a] - mem[b]), mem[a] + mem[b], 0))
        used = {d for pair in pairs for d in pair}
        singles = ((i,) for i in range(cards) if i not in used)
        paired = iter(pairs)
        devs_by_g = [next(paired) if w == 2 else next(singles) for w in ws]

    ng = len(ws)
    weights = [sum(mem[d] for d in devs) for devs in devs_by_g]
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


def split_width(total: int, tile: int, a: int, b: int) -> int:
    """First rank's share of total elements in whole tiles given a and b usable bytes.

    Minimize the larger share of either budget. Prefer less skew on a tie. Both ranks must
    be nonempty. Raise ValueError if no aligned pair exists or a budget is not positive.
    """
    if tile <= 0 or total < 2 * tile or total % tile or min(a, b) <= 0:
        raise ValueError(f"cannot split {total} elements into two nonempty ranks aligned to {tile}")
    # Compute in the larger rank's orientation so reversing the devices reverses the cut.
    if a < b:
        return total - split_width(total, tile, b, a)
    n = total // tile
    low = max(1, min(n - 1, n * a // (a + b)))
    counts = {low, min(n - 1, low + 1)}
    return tile * min(counts, key=lambda k: (max(k * b, (n - k) * a), abs(2 * k - n), -k))


def rank_widths(
    groups: Sequence[Group],
    vram: Sequence[int],
    fixed: Sequence[int],
    hidden: int,
    alignment: Sequence[int],
    *,
    min_hidden: int = 0,
    keys: int = 0,
    key_tile: int = 1,
    spread_keys: bool = False,
    vocab: int = 0,
    ff_cuts: Sequence[int] = (),
) -> tuple[Rank, ...]:
    """Plan local tensor widths in physical card order. vram gives per-device limits in bytes;
    fixed gives each group's estimated fixed bytes per rank. alignment is the joint expert tile
    per group. min_hidden bounds a local activation buffer. keys and vocab are optional global dimensions.
    spread_keys weights recurrent keys by capacity even when other tensors can split unevenly.
    Return () for symmetric planning. Raise PlanError if the dimensions cannot be partitioned as requested.
    """
    forced = not vram or os.environ.get("ENGINE_EQUAL_SPLIT") == "1"
    ranks = [Rank(limit=v) for v in vram]
    asymmetric = False
    for g in groups:
        if g.w != 2:
            continue
        i, j = g.devs
        tile = alignment[g.g]
        floor = min_hidden or tile
        head = vocab if g == groups[-1] else 0
        if head % 2:
            raise PlanError(f"group {g.g}: cannot divide output projection of {head} rows between two ranks")
        if tile <= 0 or floor < tile or floor % tile or hidden < 2 * floor or hidden % tile:
            raise PlanError(f"group {g.g}: cannot split {hidden} expert channels at alignment {tile}, minimum {floor}")
        if keys and (key_tile <= 0 or keys < 2 * key_tile or keys % key_tile):
            raise PlanError(f"group {g.g}: cannot split recurrent state of {keys} keys at alignment {key_tile}")
        even = hidden % (2 * tile) == 0 and (not keys or keys % (2 * key_tile) == 0)
        if forced and not even:
            raise PlanError(
                f"group {g.g}: equal split of {hidden} channels and {keys} keys needs tiles {tile}, {key_tile}"
            )
        if forced or (vram[i] == vram[j] and even):
            continue
        a, b = (max(1, vram[d] - fixed[g.g]) for d in g.devs)
        override = ff_cuts[g.g] if g.g < len(ff_cuts) else 0
        if override:
            if override < floor or override > hidden - floor or override % tile:
                raise PlanError(
                    f"group {g.g}: invalid expert cut {override} of {hidden} at alignment {tile}, minimum {floor}"
                )
            ff = override
        else:
            ff = min(hidden - floor, max(floor, split_width(hidden, tile, a, b)))
        kh = split_width(keys, key_tile, a, b) if keys else 0
        rows = split_width(head, 256, a, b) if head and head % 256 == 0 and head >= 512 else head // 2
        # Recurrent states synchronize at every layer. Prefer to use spare
        # memory for expert weights and the final output before skewing them.
        if not spread_keys and keys and keys % (2 * key_tile) == 0 and (2 * ff != hidden or 2 * rows != head):
            kh = keys // 2
        ranks[i] = Rank("", vram[i], ff, kh, rows, ff_alignment=tile, ff_min=floor)
        ranks[j] = Rank("", vram[j], hidden - ff, keys - kh, head - rows, ff_alignment=tile, ff_min=floor)
        asymmetric |= (2 * ff, 2 * kh, 2 * rows) != (hidden, keys, head)
    return tuple(ranks) if asymmetric else ()
