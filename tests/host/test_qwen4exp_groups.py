"""Grouped multi-card planning for qwen4exp (1..8 cards, mixed VRAM, ENGINE_GROUPS)."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest

from engine import fit, host
from engine.api.interface import EngineFacts
from engine.api.mock import MockEngine
from engine.memory_plan import GIB, plan, working_file
from engine.models import qwen_family
from engine.models.qwen4exp.groups import default_group_widths, page_classes_of, parse_group_widths, plan_groups
from engine.models.qwen4exp.memory import memory_sizer, model_memory, ple_history_bytes
from engine.models.qwen4exp.setup import memory_plan
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.groups import rank_widths, split_width
from engine.scheduler import Scheduler
from tests.helpers import plan_options

TABLE = from_tsv()


def test_default_widths_and_apportionment_for_one_to_eight_cards() -> None:
    for n in range(1, 9):
        widths = default_group_widths(n)
        assert sum(widths) == n
        assert all(w in (1, 2) for w in widths)
        assert widths.count(1) <= 1
        groups = plan_groups(n, [24 * GIB] * n, 48, head_draft_bytes=0)
        assert len(groups) == len(widths)
        assert page_classes_of(groups) == (1 if n == 1 else 2)
        assert groups[0].l0 == 0
        assert groups[-1].l1 == 48
        for a, b in pairwise(groups):
            assert a.l1 == b.l0
            assert a.l1 > a.l0
        devs = [d for grp in groups for d in grp.devs]
        assert sorted(devs) == list(range(n))


def test_mixed_vram_pairs_matching_cards_and_weights_layers() -> None:
    groups = plan_groups(3, [24 * GIB, 16 * GIB, 24 * GIB], 48, head_draft_bytes=0)
    assert len(groups) == 2
    assert groups[0].devs == (0, 2)
    assert groups[1].devs == (1,)
    assert (groups[0].l1 - groups[0].l0, groups[1].l1 - groups[1].l0) == (36, 12)

    weighted = plan_groups(3, [24 * GIB, 16 * GIB, 24 * GIB], 48, head_draft_bytes=2 * GIB)
    assert (weighted[0].l1 - weighted[0].l0, weighted[1].l1 - weighted[1].l0) == (37, 11)


def test_mixed_vram_discounts_only_the_output_matrix_for_layer_placement() -> None:
    # Charging the small output mixer too would move one more layer onto the pair.
    memory = model_memory(TABLE, cards=3, draft_shapes={}, card_vram=(24 * GIB, 1233 * GIB // 100, 24 * GIB))
    assert memory.groups == ((0, 2), (1,))
    assert memory.group_layers == ((0, 38), (38, 48))


def test_multiple_groups_ignore_a_scalar_working_cache() -> None:
    vrams = (24 * GIB, 16 * GIB, 24 * GIB)
    memory = model_memory(TABLE, cards=3, card_vram=vrams)
    options = plan_options(cards=3, card_vram=vrams, usable_vram=min(vrams), slots=1, context=32768)
    cold = plan(memory, options)
    assert cold.grouped
    assert plan(memory, replace(options, working_per_card=64 * GIB)) == cold


def test_parse_group_widths_validation() -> None:
    assert parse_group_widths("", 3) == ()
    assert parse_group_widths("1,1", 2) == (1, 1)
    assert parse_group_widths(" 1 , 2 ", 3) == (1, 2)
    for bad, n in (("3", 3), ("0,2", 2), ("2,2", 3), ("2,,1", 3), ("2,x", 3)):
        with pytest.raises(ValueError, match="ENGINE_GROUPS"):
            parse_group_widths(bad, n)


def test_memory_plan_scales_from_one_to_eight_cards() -> None:
    cached: list[int] = []
    for n in range(1, 9):
        m = model_memory(TABLE, cards=n)
        p = plan(m, plan_options(cards=n, slots=1, context=32_768))
        assert p.cards == n
        assert 0 < p.experts_cached <= p.experts_total
        assert p.arena_bytes == (p.experts_total - p.experts_cached) * m.expert_bytes
        cached.append(p.experts_cached)
    assert cached[0] < cached[1] < cached[2] <= cached[3] <= cached[-1]
    assert cached[-1] == TABLE.layers * TABLE.experts_per_layer


def test_engine_groups_env_override_splits_two_cards_into_singles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_GROUPS", "1,1")
    m = model_memory(TABLE, cards=2)
    assert m.groups == ((0,), (1,))
    assert m.page_classes == 1
    p = plan(m, plan_options(cards=2, slots=1, context=32_768))
    assert p.cards == 2
    assert p.experts_cached > 0


def test_heterogeneous_vram_plan_and_fit_rows() -> None:
    vrams = (24 * GIB, 24 * GIB, 16 * GIB)
    m = model_memory(TABLE, cards=3, card_vram=vrams)
    opts = plan_options(cards=3, usable_vram=16 * GIB, card_vram=vrams, slots=1, context=32_768)
    p = plan(m, opts)
    assert len(p.card_free) == 3
    two_card = plan(model_memory(TABLE, cards=2), plan_options(cards=2, slots=1, context=32_768))
    assert p.experts_cached > two_card.experts_cached

    cards = [
        host.Card("Arc B60", f"0000:0{i}:00.0", mem, 0xE211, 0, 20, 4, 8, 16 * 10**9) for i, mem in enumerate(vrams)
    ]
    rows = fit.card_rows(cards, p)
    by_key = {r.key: r for r in rows}
    assert by_key["card0"].plan == "24.00GiB"
    assert by_key["card1"].plan == "24.00GiB"
    assert by_key["card2"].plan == "16.00GiB"


@pytest.mark.parametrize(("small", "large"), [(16, 24), (12, 24), (24, 32)])
def test_coupled_experts_gain_capacity_in_both_orders(monkeypatch: pytest.MonkeyPatch, small: int, large: int):
    first = None
    for a, b in ((large, small), (small, large)):
        vram = a * GIB, b * GIB
        opts = plan_options(cards=2, usable_vram=min(vram), card_vram=vram, slots=1, context=32768)
        monkeypatch.setenv("ENGINE_EQUAL_SPLIT", "1")
        equal = plan(model_memory(TABLE, cards=2, card_vram=vram), opts)
        assert not equal.ranks
        monkeypatch.delenv("ENGINE_EQUAL_SPLIT")
        mixed = model_memory(TABLE, cards=2, card_vram=vram)
        p = plan(mixed, opts)
        assert p.experts_cached > equal.experts_cached
        assert p.arena_bytes < equal.arena_bytes
        assert mixed.groups == ((0, 1),)
        assert len(p.ranks) == 2
        x, y = p.ranks
        assert (x.ff > y.ff) == (a > b)
        assert x.ff + y.ff == mixed.banks.target[0].hidden
        assert not (x.ff % 64)
        assert not (y.ff % 64)
        assert x.keys == y.keys == 8
        assert mixed.card_staging_per_uncached == tuple(
            qwen_family.STAGED_LAYERS * max(row[r] for row in mixed.rank_slot_bytes) for r in (1, 0)
        )
        assert x.vocab + y.vocab == 248320
        assert x.vocab % 256 == y.vocab % 256 == 0
        for row, size in zip(mixed.rank_slot_bytes, mixed.expert_sizes, strict=True):
            assert sum(row) == size
            assert row[0] * y.ff == row[1] * x.ff
        if first:
            assert p.ranks == first.ranks[::-1]
            assert p.experts_cached == first.experts_cached
        first = p


@pytest.mark.parametrize("spread", [False, True])
def test_uneven_projections_stay_with_their_layer_group(monkeypatch: pytest.MonkeyPatch, spread: bool) -> None:
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    # A non-contiguous pair, a singleton and a final pair holding the output.
    groups = ((0, 2), (1,), (3, 4))
    budgets = tuple(gib * GIB for gib in (24, 20, 16, 16, 24))
    equal = model_memory(TABLE, cards=5, devices=groups, card_vram=budgets, equal=True)
    mixed = model_memory(TABLE, cards=5, devices=groups, card_vram=budgets, spread_keys=spread)
    assert mixed.group_layers == equal.group_layers
    assert mixed.card_weights[1] == equal.card_weights[1]
    for big, small in ((0, 2), (4, 3)):
        difference = mixed.card_weights[big] - equal.card_weights[big]
        assert difference > 0
        assert difference == equal.card_weights[small] - mixed.card_weights[small]
        assert (mixed.ranks[big].keys > mixed.ranks[small].keys) == spread
    assert not any(r.vocab for r in mixed.ranks[:3])
    assert mixed.ranks[3].vocab + mixed.ranks[4].vocab == TABLE.vocab
    swapped = model_memory(
        TABLE, cards=5, devices=groups, card_vram=tuple(budgets[d] for d in (2, 1, 0, 4, 3)), spread_keys=spread
    )
    assert swapped.card_weights == tuple(mixed.card_weights[d] for d in (2, 1, 0, 4, 3))


def test_alternative_cuts_share_the_scan_but_not_rank_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    limits = 24 * GIB, 16 * GIB
    options = plan_options(cards=2, card_vram=limits, usable_vram=min(limits), slots=1, context=8192)
    with (
        patch.object(qwen_family, "plan_groups", wraps=qwen_family.plan_groups) as groups,
        patch("engine.models.qwen4exp.memory.split_of", wraps=split_of) as split,
    ):
        size = memory_sizer(TABLE, 2, {}, card_vram=limits, devices=((0, 1),), mtp_expert_bytes=None)
        # Price in reverse order, after every candidate has captured its working and reserve functions.
        cuts = [(False, False), (True, False), (False, True)]
        sizes = [size(equal, spread) for equal, spread in cuts]
        groups.assert_called_once()
        assert split.call_count == len(TABLE.tensors)
    for (equal, spread), memory in reversed(list(zip(cuts, sizes, strict=True))):
        fresh = model_memory(TABLE, 2, {}, card_vram=limits, devices=((0, 1),), equal=equal, spread_keys=spread)
        assert plan(memory, options) == plan(fresh, options)


def test_balance_when_extra_capacity_would_be_idle(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    for a, b in ((24, 16), (16, 24)):
        vram = a * GIB, b * GIB
        options = plan_options(cards=2, usable_vram=min(vram), card_vram=vram, slots=1, context=32768)
        chosen = memory_plan(TABLE, options)
        balanced = memory_plan(TABLE, options.placed(equal=True))
        assert chosen.ranks
        assert not balanced.ranks
        assert (chosen.ranks[0].ff > chosen.ranks[1].ff) == (a > b)
        assert chosen.experts_cached > balanced.experts_cached
        assert chosen.arena_bytes < balanced.arena_bytes
        assert not memory_plan(TABLE, replace(options, experts_per_layer=8)).ranks

    plenty = replace(options, usable_vram=48 * GIB, card_vram=(64 * GIB, 48 * GIB))
    full = memory_plan(TABLE, plenty)
    assert full.experts_cached == TABLE.layers * TABLE.experts_per_layer
    assert not full.ranks


def test_alignment_and_narrow_activation_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    assert split_width(2, 1, 30, 1) == 1
    assert split_width(5, 1, 3, 2) == 3
    for total, tile in [(1, 1), (9, 2), (32, 0)]:
        with pytest.raises(ValueError, match="cannot split"):
            split_width(total, tile, 30, 20)
    groups = plan_groups(2, [24, 8], 28)
    assert not rank_widths(groups, [24, 24], [6], 4096, [128], min_hidden=768)
    # If the output is elsewhere and each expert is two blocks, only recurrent slices can use spare room.
    left, right = rank_widths(groups, [24, 16], [6], 512, [256], keys=16, key_tile=2)
    assert left.ff == right.ff == 256
    assert (left.keys, right.keys) == (10, 6)
    ranks = rank_widths(groups, [24, 8], [7], 4096, [128], min_hidden=768)
    assert [r.ff for r in ranks] == [3328, 768]


def test_irregular_tiles_do_not_fall_back_to_an_illegal_half(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    groups = plan_groups(2, [24, 24], 40)
    ranks = rank_widths(groups, [24, 24], [4], 768, [256], keys=16, key_tile=2)
    assert [r.ff for r in ranks] == [512, 256]
    assert [r.keys for r in ranks] == [8, 8]
    assert [r.ff_alignment for r in ranks] == [256, 256]
    reverse = rank_widths(groups, [16, 24], [4], 768, [256])
    assert [r.ff for r in reverse] == [256, 512]
    with pytest.raises(ValueError, match=r"output.*513"):
        rank_widths(groups, [24, 16], [4], 768, [256], vocab=513)
    with pytest.raises(ValueError, match=r"recurrent.*15"):
        rank_widths(groups, [24, 16], [4], 768, [256], keys=15, key_tile=2)
    monkeypatch.setenv("ENGINE_EQUAL_SPLIT", "1")
    with pytest.raises(ValueError, match=r"768.*256"):
        rank_widths(groups, [24, 16], [4], 768, [256])


def test_balancing_a_full_cache_still_needs_whole_tiles(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    # Nine prompt tiles. Even though all the experts fit, two halves would split a tile.
    fields = {k: 576 if k.endswith("feed_forward_length") else v for k, v in TABLE.fields.items()}
    tensors = tuple(
        replace(t, shape=tuple(576 if d == 640 else d for d in t.shape), nbytes=t.nbytes * 9 // 10)
        if "ffn_" in t.name and 640 in t.shape
        else t
        for t in TABLE.tensors
    )
    table = replace(TABLE, fields=fields, tensors=tensors)
    vram = (64 * GIB,) * 2
    options = plan_options(cards=2, card_vram=vram, usable_vram=min(vram), slots=1, context=4096, draft=False)
    result = memory_plan(table, options)
    assert result.experts_cached == result.experts_total
    assert [r.ff for r in result.ranks] == [320, 256]
    with pytest.raises(ValueError, match="equal split"):
        memory_plan(table, options.placed(equal=True))


def test_choose_split_steps_back_from_over_skewed_cut(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    vram = (48 * GIB, 28 * GIB)
    options = plan_options(cards=2, card_vram=vram, usable_vram=min(vram), slots=1, context=32768, draft=True)
    result = memory_plan(TABLE, options)
    assert result.experts_cached == result.experts_total
    assert result.streamed_kv_bytes == 0
    assert [r.ff for r in result.ranks] == [384, 256]


def test_three_card_tie_leaves_largest_card_in_final_group():
    fwd = plan_groups(3, [24 * GIB, 20 * GIB, 16 * GIB], 48)
    rev = plan_groups(3, [16 * GIB, 20 * GIB, 24 * GIB], 48)
    assert fwd[1].devs == (0,)
    assert rev[1].devs == (2,)
    assert sorted(fwd[0].devs) == [1, 2]
    assert sorted(rev[0].devs) == [0, 1]


def test_working_file_separates_card_vram_and_groups(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    base = working_file(tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 24 * GIB)), "draft=None")
    mixed = working_file(tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 16 * GIB)), "draft=None")
    assert mixed != base
    options = plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 16 * GIB))
    custom = options.placed(devices=((0, 2), (1,)))
    assert working_file(tmp_path, model, custom, "draft=None") != mixed
    monkeypatch.setenv("ENGINE_EQUAL_SPLIT", "1")
    assert working_file(tmp_path, model, options, "draft=None") != mixed
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT")
    assert working_file(tmp_path, model, options.placed(equal=True), "draft=None") != mixed
    monkeypatch.setenv("ENGINE_GROUPS", "1,1,1")
    singles = working_file(
        tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 24 * GIB)), "draft=None"
    )
    assert singles != base


def test_scheduler_uses_facts_page_classes_for_three_cards() -> None:
    facts = EngineFacts(
        cards=3,
        slots=2,
        max_context=1024,
        pages=512,
        checkpoints=4,
        experts_cached=256,
        vram_used=(1, 1, 1),
        vram_free=(),
        host_pinned=0,
        timing_fd=-1,
        version="test",
        page_classes=2,
    )
    sched = Scheduler(MockEngine(), facts)
    assert sched.state.pool.classes == 2


def test_checkpoint_history_counts_the_ranks_holding_layer_one() -> None:
    pair = model_memory(TABLE, cards=3, widths=(2, 1))
    single = model_memory(TABLE, cards=3, widths=(1, 2))
    assert pair.checkpoint_bytes == single.checkpoint_bytes + ple_history_bytes(TABLE)
    page = 2 << 20
    opts = plan_options(cards=2, checkpoints=8, hugetlb_pool=64 * GIB, huge_page=page)
    assert plan(model_memory(TABLE, cards=2), opts).host_page_budget().checkpoints == 452 * page


def test_only_the_group_holding_layer_one_reserves_history() -> None:
    memory = model_memory(TABLE, 2, {}, widths=(1, 1))
    with patch.object(qwen_family, "ple_history_bytes", return_value=0):
        without = model_memory(TABLE, 2, {}, widths=(1, 1))
    ple = ple_history_bytes(TABLE)
    assert memory.checkpoint_bytes == without.checkpoint_bytes + ple
    assert memory.card_reserve_of is not None
    assert without.card_reserve_of is not None
    opts = plan_options(cards=2, context=4096)
    first, second = without.card_reserve_of(opts)
    assert memory.card_reserve_of(opts) == (first + ple, second)
