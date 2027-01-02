"""Live placements, including in-flight and queued requests. No model files or devices."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, fields, replace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

import protocol
from engine import host
from engine.api.interface import PageOp
from engine.memory_plan import GIB, MemoryPlan, PlanOptions, SplitPlan, Tiers
from engine.models.qwen4exp.setup import open_config
from engine.placement import Controller, Inventory, bind, members, overlap
from engine.seqstate.manager import SeqState
from engine.seqstate.pages import HIGH_BLOCK, PagePool, PoolExhausted
from frontend.admin import Admin, routes
from frontend.engine_client import EngineClient
from tests.helpers import facts_of, plan_options

A, B = "0000:01:00.0", "0000:02:00.0"


def test_default_plan_wire_format_and_live_replanning():
    # The verifier imports the current checkout but reconstructs its plan in the other interpreter.
    options = plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2, slots=2, context=4096)
    config, plan = open_config(None, options)
    assert config.replan is not None
    wire = json.loads(json.dumps(asdict(plan), allow_nan=False))
    assert set(wire) == {f.name for f in fields(MemoryPlan)}
    assert "draft_codebook_bytes" not in wire
    assert set(wire["options"]) == {f.name for f in fields(PlanOptions)}
    skewed = config.replan(replace(options, usable_vram=16 * GIB, card_vram=(24 * GIB, 16 * GIB)))
    assert skewed.ranks
    assert json.loads(json.dumps(asdict(skewed)))["widths"] == [asdict(r) for r in skewed.ranks]


def test_staged_prompt_channels_follow_the_group_not_the_device_order(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    limits = (16 * GIB, 16 * GIB, 10 * GIB, 10 * GIB)
    cards = [host.Card("test", f"0000:0{i}:00.0", cap, 0, 0, 0, -1, -1, -1) for i, cap in enumerate(limits, 1)]
    options = plan_options(cards=4, usable_vram=min(limits), card_vram=limits, slots=1, context=4096)
    options = options.placed(devices=((0, 2), (1, 3)))
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    assert all(r.stage_peer for r in config.ranks)
    parts: tuple[dict[str, object], ...] = tuple(
        {"group": i % 2, "rank": i // 2, "ff_first": 640 - r.ff if i >= 2 else 0, "ff_end": 640 if i >= 2 else r.ff}
        for i, r in enumerate(config.ranks)
    )
    facts = replace(facts_of(config), placement=parts)
    control = Controller(Inventory.read(cards, None), options, config, plan, True, facts)
    current = control.current(facts)
    for i, card in enumerate(current):
        peer = parts[(i + 2) % 4]
        assert card["ff_alignment"] == card["ff_min"] == 64
        assert card["staged_ff_first"] == peer["ff_first"]
        assert card["staged_ff_end"] == peer["ff_end"]
        assert "staged_ff_first" not in parts[i]


def test_pci_caps_and_order(monkeypatch: pytest.MonkeyPatch):
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (B, A)]
    monkeypatch.setenv("ENGINE_GPUS", f"{A},{B}")
    monkeypatch.setenv("ENGINE_GPU_LIMITS", f"{B}=16")
    devices = Inventory.read(cards, 22)
    selected, limits = devices.select(devices.initial())
    assert selected == cards[::-1]
    assert limits == (22 * GIB, 16 * GIB)
    change = protocol.Reshard((B, A), (24 * GIB, 12 * GIB))
    assert protocol.parse_command(change.encode()) == change
    assert devices.select(change) == (cards, (16 * GIB, 12 * GIB))
    with pytest.raises(ValueError, match="not visible"):
        devices.select(protocol.Reshard(("0000:03:00.0",)))
    monkeypatch.setenv("ENGINE_GPU_LIMITS", f"{B}=16,{B}=12")
    with pytest.raises(ValueError, match="duplicate"):
        Inventory.read(cards, None)


def test_group_cost_and_non_adjacent_links(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_NO_P2P", raising=False)
    monkeypatch.delenv("ENGINE_GROUPS", raising=False)
    c = "0000:03:00.0"
    cards = [
        host.Card("test", d, 24 * GIB, 0, 0, 20, 4, 8, 16 * 10**9, peers=peers)
        for d, peers in ((A, (c,)), (B, (A,)), (c, (A,)))
    ]
    limits = 24 * GIB, 24 * GIB, 16 * GIB
    assert members(cards, limits) == ((0, 2), (1,))
    monkeypatch.setenv("ENGINE_NO_P2P", "1")
    assert members(cards, limits) == ((0, 1), (2,))
    equal = (24 * GIB,) * 3
    assert not members(cards, equal)
    assert members(cards, equal, original=4, keep=((B, c),)) == ((1, 2), (0,))
    monkeypatch.setenv("ENGINE_GROUPS", "1,1")
    assert members(cards, limits, original=2) == ((0, 1), (2,))
    assert members(cards[:2], limits[:2], original=2) == ((0,), (1,))


def test_unusable_target_does_not_search_for_different_request_settings(monkeypatch: pytest.MonkeyPatch):
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    options = plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2, slots=2, context=4096)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    control = Controller(Inventory.read(cards, None), options, config, plan, False, facts_of(config))

    def unexpected(*_args: object) -> None:
        pytest.fail("searched restart options")

    monkeypatch.setattr("engine.memory_plan._what_fits", unexpected)
    for limits, why in (
        ((24 * GIB, GIB), "reserve"),
        ((24 * GIB, 4 * GIB), "target rank 1"),
        ((4 * GIB, 24 * GIB), "target rank 0"),
    ):
        reply = control.prepare(protocol.Reshard((A, B), limits))
        assert isinstance(reply, protocol.Placement)
        assert reply.phase == "failed"
        assert why in str(reply.data["error"])
    assert control.config is config
    assert control.plan is plan


def test_refuse_peak_even_when_both_endpoints_fit():
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    inventory = Inventory.read(cards, None)
    options = plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2, slots=2, context=4096)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    facts = replace(facts_of(config), host_pinned=plan.arena_bytes)
    # Reverse the pair without changing its budgets. Both layouts fit, but the staging window doesn't.
    control = Controller(inventory, replace(options, ram_max=plan.host_bytes), config, plan, False, facts)
    refusal = control.prepare(protocol.Reshard((B, A)))
    assert isinstance(refusal, protocol.Placement)
    assert refusal.phase == "failed"
    assert "estimated transition peak" in str(refusal.data["error"])
    assert control.config is config
    assert control.active is facts
    assert control.plan is plan


def test_larger_arena_displaces_checkpoint_slabs_but_not_the_live_ngram_table(monkeypatch: pytest.MonkeyPatch):
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    options = plan_options(
        cards=2,
        usable_vram=24 * GIB,
        card_vram=(24 * GIB,) * 2,
        slots=2,
        context=4096,
        checkpoints=2,
        hugetlb_pool=64 * GIB,
        huge_page=GIB,
    )
    _, size = open_config(None, options)
    arena = size.arena_hugetlb_claim
    ck = options.slab_bytes(size.checkpoint_bytes)
    assert ck > 0
    options = replace(options, hugetlb_pool=arena + ck + 3 * GIB, ngram_hugetlb=2 * GIB, checkpoint_hugetlb=ck)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    facts = replace(facts_of(config), arena_huge_bytes=arena, host_pinned=plan.arena_bytes)
    machine = host.Host(None, None, None, None, None, None, 4, None, 4, frozenset(), "test", GIB, GIB)
    monkeypatch.setattr(host, "read", lambda: machine)
    control = Controller(Inventory.read(cards, None), options, config, plan, True, facts)
    single = control.prepare(protocol.Reshard((B,)))
    assert not isinstance(single, protocol.Placement)
    assert single.plan.arena_hugetlb_claim == arena + GIB
    assert single.config.checkpoint_hugetlb == 0
    assert single.plan.checkpoint_bytes > 0
    assert single.plan.checkpoint_reserved_bytes == 0
    assert single.plan.options.ngram_hugetlb == 2 * GIB

    # On return, a smaller arena will give back a piece, but not until after publication.
    machine = replace(machine, huge_pages_free=0)
    control.active = replace(facts_of(single.config), arena_huge_bytes=arena + GIB, host_pinned=single.plan.arena_bytes)
    control.config, control.plan = single.config, single.plan
    pair = control.prepare(protocol.Reshard((A, B)))
    assert not isinstance(pair, protocol.Placement)
    assert pair.config.kv_hugetlb == pair.config.checkpoint_hugetlb == 0
    assert pair.plan.arena_hugetlb_claim == arena


def test_restore_to_startup_shape_preserves_measured_working_per_card(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    measured = 2 * GIB
    options = plan_options(
        cards=2,
        usable_vram=24 * GIB,
        card_vram=(24 * GIB,) * 2,
        slots=1,
        context=4096,
        working_per_card=measured,
    )
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    facts = facts_of(config)
    control = Controller(Inventory.read(cards, None), options, config, plan, False, facts)
    single = control.prepare(protocol.Reshard((A,)))
    assert not isinstance(single, protocol.Placement)
    assert single.plan.options.working_per_card is None
    control.config, control.plan, control.active = single.config, single.plan, facts_of(single.config)
    restored = control.prepare(protocol.Reshard((A, B)))
    assert not isinstance(restored, protocol.Placement)
    assert restored.plan.options.working_per_card == measured


@pytest.mark.parametrize(("context", "kv_tokens"), [(4100, 0), (4096, 4097)])
def test_live_pair_aligns_an_odd_qwen_pool(context: int, kv_tokens: int):
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    options = plan_options(cards=1, usable_vram=24 * GIB, slots=1, context=context, kv_tokens=kv_tokens)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards[:1], plan))
    assert config.pages == 1025
    control = Controller(Inventory.read(cards, None), options, config, plan, False, facts_of(config))
    pair = control.prepare(protocol.Reshard((A, B)))
    assert not isinstance(pair, protocol.Placement)
    state = SeqState(config.slots, config.pages, config.checkpoints, classes=plan.page_classes)
    state.check_remap(pair.config.pages, pair.plan.page_classes)
    _, commit = state.remap(pair.config.pages, pair.plan.page_classes)
    commit()
    assert pair.config.pages == pair.plan.pages == state.pool.size == 1026
    assert state.pool.spare() == (513, 513)
    assert config.replan is not None
    exact = config.replan(replace(pair.plan.options, kv_tokens=4104))
    assert pair.plan.working_per_card == exact.working_per_card
    assert pair.plan.card_free == exact.card_free


def test_overlap_reuses_selector_codebooks_but_not_projection_scratch():
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    config, plan = open_config(None, plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2))
    config = replace(config, ranks=bind(cards, plan))
    facts = facts_of(config)
    base, pinned = overlap(plan, facts, config, plan, config.ranks)
    books, scratch = 4 * 256 * 248320, 4 * 256 * 16
    args = {f.name: getattr(plan, f.name) for f in fields(MemoryPlan)}
    args.update(options=plan.options.placed(live=True), draft_host_bytes=books + scratch)
    draft = SplitPlan(**args, draft_codebook_bytes=books)
    assert draft.host_bytes == plan.host_bytes + books + scratch
    source = replace(plan, draft_host_bytes=books + scratch)
    assert overlap(source, facts, config, draft, config.ranks) == (base + scratch, pinned + scratch)
    assert overlap(plan, facts, config, draft, config.ranks) == (base + books + scratch, pinned + scratch)


def test_peak_covers_a_widening_rank_and_new_disk_slots():
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    options = plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    facts = replace(
        facts_of(config),
        host_pinned=plan.arena_bytes,
        vram_used=(23 * GIB, 23 * GIB),
        placement=({"expert_bytes": 20 * GIB}, {"expert_bytes": 20 * GIB}),
    )
    # B becomes a full-width rank before the first new expert bank can supply undo data.
    target = replace(plan, card_free=(12 * GIB,))
    ranks = config.ranks[1:]
    estimated, pinned = overlap(plan, facts, config, target, ranks)
    assert estimated >= pinned + 11 * GIB
    # A partial final page on the retained rank needs a separate rollback image.
    packed = replace(config, deterministic=True)
    small = replace(plan, options=replace(options, vm_blocks=(2 << 20, 1 << 20)))
    large = replace(plan, options=replace(options, vm_blocks=(2 << 20, 2 << 20)))
    before, _ = overlap(small, facts, packed, target, ranks)
    after, _ = overlap(large, facts, packed, target, ranks)
    assert after - before == (len(plan.banks.cuts) - 1) << 20
    # Never count a file as backup for displaced resident weights.
    disk = Tiers((GIB,), (2,), (6,), (3,), (1,))
    peak, _ = overlap(replace(plan, tiers=None), facts, config, replace(target, tiers=disk), ranks)
    base, _ = overlap(replace(plan, tiers=None), facts, config, replace(target, tiers=None), ranks)
    assert peak - base == 3 * GIB


def test_full_rank_does_not_reserve_an_undo_image_for_spare_pages():
    card = host.Card("test", A, 24 * GIB, 0, 0, 0, -1, -1, -1)
    options = plan_options(cards=1, usable_vram=24 * GIB, card_vram=(24 * GIB,))
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind([card], plan))
    plan = replace(plan, card_free=(20 * GIB,), prompt_staging_per_card=0)

    def estimate(count: int) -> int:
        facts = replace(
            facts_of(config),
            vram_used=(23 * GIB,),
            placement=({"expert_bytes": 8 * GIB, "cached_experts": count},),
        )
        return overlap(plan, facts, config, plan, config.ranks)[0]

    full = plan.banks.offsets[-1]
    assert estimate(full) + 10 * GIB < estimate(full - 1)


def test_preflight_charges_unread_banks_when_a_survivor_moves_to_the_first_group():
    ids = (A, B, "0000:03:00.0", "0000:04:00.0")
    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in ids]
    options = plan_options(cards=4, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 4).placed(devices=((0, 2), (1, 3)))
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan))
    assert config.replan is not None
    front, back = plan.bank_span(0), plan.bank_span(1)
    assert plan.bank_span(2) == front
    assert plan.bank_span(3) == back
    assert 0 == front[0] < front[1] == back[0] < back[1] == plan.layers
    facts = replace(
        facts_of(config),
        vram_used=(23 * GIB,) * 4,
        placement=tuple(
            {"layers_first": lo, "layers_end": hi, "expert_bytes": 14 * GIB}
            for lo, hi in (plan.banks.blocks(*plan.bank_span(d)) for d in range(4))
        ),
    )
    shifted = config.replan(options.placed(devices=((1, 3), (0, 2))))
    base, _ = overlap(plan, facts, config, plan, config.ranks)
    peak, _ = overlap(plan, facts, config, shifted, bind(cards, shifted))
    assert peak >= base + 24 * GIB
    # A less full original placement can absorb part of the shift on the cards.
    roomy = replace(facts, vram_used=(20 * GIB,) * 4)
    smaller, _ = overlap(plan, roomy, config, shifted, bind(cards, shifted))
    assert smaller < peak - 12 * GIB


def test_planner_failure_leaves_the_control_reader_usable():
    def broken(options: PlanOptions) -> MemoryPlan:
        raise RuntimeError("backend sizing error")

    cards = [host.Card("test", d, 24 * GIB, 0, 0, 0, -1, -1, -1) for d in (A, B)]
    options = plan_options(cards=2, usable_vram=24 * GIB, card_vram=(24 * GIB,) * 2)
    config, plan = open_config(None, options)
    config = replace(config, ranks=bind(cards, plan), replan=broken)
    control = Controller(Inventory.read(cards, None), options, config, plan, False, facts_of(config))
    refusal = control.prepare(protocol.Reshard((B, A)))
    assert isinstance(refusal, protocol.Placement)
    assert refusal.phase == "failed"
    assert not isinstance(control.prepare(protocol.Reshard((A, B))), protocol.Placement)


def test_repack_tracks_the_last_lent_block_and_lowest_free_page():
    n = HIGH_BLOCK + 1
    old = PagePool(2 * HIGH_BLOCK)
    old.reserve(n)
    table = [old.take() for _ in range(n)]
    pool, _ = old.repack(3 * HIGH_BLOCK, 2, [table])
    assert pool.high == 2 * HIGH_BLOCK
    pool.decref(HIGH_BLOCK)
    assert pool.high == HIGH_BLOCK
    pool.reserve((1, 1))
    assert pool.take(0) == HIGH_BLOCK
    assert pool.take(1) == HIGH_BLOCK + 1
    assert pool.high == 2 * HIGH_BLOCK
    assert old.refs(HIGH_BLOCK) == 1


def test_reject_skewed_page_promises_before_allocating_a_replacement():
    # Three admitted one-page requests all need class zero, even before two have grown.
    state = SeqState(3, 12, 0)
    for token in range(3):
        ticket = state.plan_admission((token,), 1)
        assert ticket
        seq = state.admit(ticket, (token,), 1)
        if token == 0:
            assert state.grow(seq.slot, 1)
    old = state.pool
    with pytest.raises(PoolExhausted):
        state.check_remap(4, 2)
    with pytest.raises(PoolExhausted):
        state.check_remap(2, 1)
    assert state.pool is old
    assert old.reserved == 2
    assert old.free == 11
    state.check_remap(6, 2)
    _, commit = state.remap(6, 2)
    commit()
    assert state.pool.spare() == (0, 3)
    with pytest.raises(PoolExhausted):
        state.check_remap(4, 2)
    for slot in range(3):
        assert state.grow(slot, 1)
    assert sorted(s.pages[0] for s in state.sequences.values()) == [0, 2, 4]
    assert state.pool.high == 6
    for slot in range(3):
        state.release(slot)
    assert state.pool.high == 0
    assert state.pool.spare() == (3, 3)


def test_check_remap_counts_a_shared_page_only_once_and_keeps_class_identity():
    state = SeqState(2, 16, 2)
    prompt = tuple(range(9))
    ticket = state.plan_admission(prompt, 1)
    assert ticket
    a = state.admit(ticket, prompt, 1)
    assert state.grow(a.slot, 8)
    ck = state.checkpoint(a.slot, 8, kept=True)
    assert ck
    ck.ready = True
    ticket = state.plan_admission(prompt, 1)
    assert ticket
    b = state.admit(ticket, prompt, 1)
    # Two shared pages and two promised class-zero pages. Four total fit in a
    # one-class pool but not evenly in two classes. Double counting would need eight.
    state.check_remap(4, 1)
    with pytest.raises(PoolExhausted):
        state.check_remap(4, 2)
    state.check_remap(6, 2)
    mapping, commit = state.remap(6, 2)
    assert len([p for p in mapping if p >= 0]) == 2
    commit()
    assert tuple(a.pages) == tuple(b.pages) == ck.pages
    assert [state.pool.refs(p) for p in ck.pages] == [3, 3]
    assert state.pool.spare() == (0, 2)


def test_reshard_preserves_shared_refs_reservations_and_pending_copy():
    state = SeqState(2, 24, 2)
    prompt = tuple(range(28))
    admission = state.plan_admission(prompt, 12)
    assert admission
    a = state.admit(admission, prompt, 12)
    assert state.grow(a.slot, 20)
    state.take_changes(64)
    ck = state.checkpoint(a.slot, 10, kept=True)
    assert ck
    ck.ready = True
    admission = state.plan_admission(prompt, 8, ahead=4)
    assert admission
    b = state.admit(admission, prompt, 8)
    before = (state.pool, list(a.pages), list(b.pages), ck.pages, state.pending_changes)
    with pytest.raises(PoolExhausted):
        state.remap(4, 2)
    mapping, publish = state.remap(24, 2)
    assert before == (state.pool, a.pages, b.pages, ck.pages, state.pending_changes)
    promised = state.pool.reserved
    publish()
    assert b.pages[:2] == a.pages[:2] == list(ck.pages[:2])
    assert state.pool.refs(b.pages[0]) == 3
    assert state.pool.refs(ck.pages[2]) == 2
    assert state.pool.reserved == promised
    assert all(p % 2 == i % 2 for seq in (a, b) for i, p in enumerate(seq.pages))
    assert [mapping[p] for p in before[2]] == b.pages
    copy = state.take_changes(64)[-1]
    assert (copy.op, copy.source, copy.physical, copy.cells) == (PageOp.COPY, ck.pages[2], b.pages[2], 2)
    state.submitted()
    assert state.grow(b.slot, len(prompt))
    _, publish = state.remap(24, 1)
    publish()
    assert state.pool.refs(b.pages[0]) == 3
    assert state.pool.classes == 1
    state.release(a.slot)
    state.release(b.slot)
    assert state.pool.free == 24 - len(ck.pages)


class Held:
    status = "ready"
    asleep = False
    confirmed = True

    def __init__(self) -> None:
        self.info = {"placement": json.dumps([{"pci": A}, {"pci": B}]), "pid": "1"}
        self.finish = asyncio.Event()
        self.started = asyncio.Event()
        self.slept = False

    async def sleep(self, drain_ms: int) -> float:
        self.slept = True
        return 1

    async def wake(self) -> dict[str, str]:
        return self.info

    async def reshard(self, target: protocol.Reshard, report: Callable[[protocol.Placement], None]) -> None:
        report(protocol.Placement("draining", {}))
        self.started.set()
        await self.finish.wait()
        if target.devices == (A,):
            report(protocol.Placement("committed", {"current": [{"pci": A}], "release_confirmed": self.confirmed}))
        else:
            report(protocol.Placement("failed", {"error": "allocation refused"}))


def test_admin_never_releases_on_accept_or_failure():
    for d, confirmed in ((A, True), (A, False), (B, True)):
        engine = Held()
        engine.confirmed = confirmed
        handlers, _ = routes(engine, Admin(port=8081))
        app = Starlette(routes=handlers)
        url = "/admin/gpus"
        with TestClient(app, base_url="http://testserver:8080") as client:
            assert client.get(url).status_code == 404
            assert client.post(url, json={"devices": [d]}).status_code == 404
        with TestClient(app, base_url="http://testserver:8081") as client:
            assert client.get(url).json()["phase"] == "idle"
            bad_ids: tuple[list[object], ...] = ([], [A, A], ["0"], [1], [None], [{"id": A}])
            for bad in bad_ids:
                assert client.post(url, json={"devices": bad}).status_code == 400
            for bad_limit in ({A: -1}, {B: 0}, {A: True}, {A: "16"}, {A: 2**64}):
                assert client.post(url, json={"devices": [A], "limits": bad_limit}).status_code == 400
            reply = client.post(url, json={"devices": [d]})
            assert reply.status_code == 202
            assert reply.json()["released"] == []
            assert client.portal
            client.portal.call(engine.started.wait)
            assert client.post(url, json={"devices": [A]}).status_code == 409
            assert client.get(url).json()["phase"] == "draining"
            client.portal.call(engine.finish.set)
            final = client.get(url).json()
            assert final["id"] == reply.json()["id"]
            assert final["phase"] == ("committed" if d == A else "failed")
            assert final["released"] == ([B] if d == A and confirmed else [])
            if not confirmed:
                assert "unconfirmed" in final["error"]
                assert final["current"] == [{"pci": A}]
            if d == B:
                assert final["current"] == [{"pci": A}, {"pci": B}]


def test_admin_rejects_a_change_during_handoff_to_a_waiting_sleep():
    async def handoff() -> None:
        engine = Held()
        _, leases = routes(engine, Admin())
        assert (await leases.begin(protocol.Reshard((A,)))).status_code == 202
        await engine.started.wait()
        pending = asyncio.create_task(leases.sleep(0))
        await asyncio.sleep(0)  # sleep has queued behind the drain
        assert not engine.slept
        engine.finish.set()
        await asyncio.sleep(0)  # the drain released its permit, sleep has not resumed
        assert leases.placement()["phase"] == "committed"
        assert not engine.slept
        response = await leases.begin(protocol.Reshard((B,)))
        await pending
        assert response.status_code == 409
        assert leases.placement()["released"] == [B]

    asyncio.run(handoff())


def test_admin_closes_incomplete_changes_without_acknowledgement():
    class Interrupted(Held):
        async def reshard(self, target: protocol.Reshard, report: Callable[[protocol.Placement], None]) -> None:
            report(protocol.Placement("draining", {}))
            if target.devices == (A,):
                raise RuntimeError("no reply")

    handlers, _ = routes(Interrupted(), Admin())
    with TestClient(Starlette(routes=handlers)) as client:
        for d in (A, B):
            assert client.post("/admin/gpus", json={"devices": [d]}).status_code == 202
            final = client.get("/admin/gpus").json()
            assert final["phase"] == "failed"
            assert final["released"] == []


def test_live_control_with_active_and_waiting_streams(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_GPUS", f"{A},{B}")

    async def main() -> None:
        client = EngineClient(
            [
                sys.executable,
                "-m",
                "engine",
                "--backend",
                "mock",
                "--arch",
                "qwen4exp",
                "--slots",
                "2",
                "--context",
                "4096",
                "--realtime",
            ]
        )
        await client.start()
        assert len(json.loads(client.info["visible_gpus"])) == 8
        settings = protocol.Settings(temperature=0.0)
        ready = asyncio.Event()

        async def generate(i: int) -> list[int]:
            terminal = 0
            tokens: list[int] = []
            async for e in client.generate((*range(1024), i), 48, settings):
                assert not isinstance(e, protocol.Error)
                if isinstance(e, protocol.Tokens):
                    ready.set()
                    tokens.extend(e.ids)
                if isinstance(e, protocol.Done):
                    terminal += 1
                    assert e.generated == len(tokens)
            assert terminal == 1
            return tokens

        try:
            streams = [asyncio.create_task(generate(i)) for i in range(3)]
            await asyncio.wait_for(ready.wait(), 10)
            assert client.busy == 3
            all_cards = tuple(f"0000:{i:02x}:00.0" for i in range(1, 9))
            middle_removed = all_cards[:3] + all_cards[4:]
            for ids in ((B,), (B, A), (A,), all_cards, middle_removed, all_cards, (A, B)):
                replies: list[protocol.Placement] = []
                await client.reshard(protocol.Reshard(ids), replies.append)
                assert [e.phase for e in replies] == ["draining", "committed"], replies
                timing = replies[-1].data
                page_ms, drain_ms = timing["page_map_ms"], timing["drain_ms"]
                assert isinstance(page_ms, float)
                assert isinstance(drain_ms, float)
                assert 0 <= page_ms <= drain_ms
                assert [r["pci"] for r in json.loads(client.info["placement"])] == list(ids)
            replies = []
            await client.reshard(protocol.Reshard((A,), (1,)), replies.append)
            assert [e.phase for e in replies] == ["failed"]
            assert client.info["cards"] == "2"
            got = await asyncio.gather(*streams)
            assert client.state.starts == 1
            assert got == await asyncio.gather(*(generate(i) for i in range(3)))
        finally:
            await client.close()

    asyncio.run(main())
