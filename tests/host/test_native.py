"""The native engine's adapter, driven by the scheduler, over a fake of the core that follows core/api/engine_api.cpp:
a plan is one step, its page changes first, then its prompt pieces and one decode step for the slots it names; a slot
is sampled after the last row of its prompt and after each decode row; checkpoint and restore wait for the queued
plans. The fake keeps each position's token in its page, and samples from what it reads back through the slot's page
table, so a wrong table gives wrong tokens; a slot past its pages stalls."""

from __future__ import annotations

import ctypes
import io
import json
import os
import tempfile
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import protocol
from engine import fit, host, process
from engine.api import abi, native
from engine.api.interface import EngineError, ErrorCode, Event, EventKind, Image, OpenConfig, Rank, SlotSettings
from engine.api.native import NativeEngine
from engine.models.qwen4 import setup
from engine.process import report
from engine.scheduler import CheckpointRule, Scheduler, SchedulerOptions, every_16k
from engine.seqstate.disk import MIN_TOKENS, DiskTier
from tests.helpers import open_config, plan_options

VOCAB = 1000
EOS = 2
GREEDY = SlotSettings(0.0, 1.0, 1, 0.0, 0, 1.0, 0.0, 0.0, 0, 4)


def next_token(tokens: Sequence[int]) -> int:
    """The fake model: a function of every token so far, never EOS on its own."""
    h = 17
    for t in tokens:
        h = (h * 31 + t) % 1_000_003
    return 3 + h % (VOCAB - 3)


@dataclass
class _Slot:
    settings: abi.CSettings
    prompt: list[int]
    tokens: list[int] = field(default_factory=lambda: [])
    next: int = -1
    generated: int = 0
    done: bool = False
    stalled: bool = False
    steps: int = 0
    """Decode steps that fed it one of its own tokens."""


@dataclass
class FakeCore:
    prompt_chunk: int = 64
    max_ctx: int = 4096
    slots: dict[int, _Slot] = field(default_factory=lambda: {})
    plans: deque[tuple[abi.CStepPlan, list[abi.CPageChange]]] = field(default_factory=deque)
    events: deque[abi.CEvent] = field(default_factory=deque)
    timing: deque[abi.CTiming] = field(default_factory=deque)
    draft_ns: int = 0
    """The draft pass's time after each decode step, as the core's timing record for it."""
    checkpoints: dict[int, list[int]] = field(default_factory=lambda: {})
    seq: int = 0
    decode_steps: int = 0
    decode_rows: int = 0
    log: list[tuple[list[tuple[int, int]], list[int]]] = field(default_factory=lambda: [])
    """Each plan run: its pieces and its decode slots."""
    queue_limit: int = 64
    opened: tuple[int, bytes | None] = (0, None)
    """open's flags and mtp_dir."""
    image_tokens_max: int = 256
    image_patch_bytes: int = 768
    image_merge: int = 2
    images: dict[int, list[Image]] = field(default_factory=lambda: {})
    """Each slot's images, as admit_images gave them."""
    cards: int = 2
    private_prefix_tail: bool = False
    npp: int = 0
    kv_pages: int = 0
    table: dict[int, list[int]] = field(default_factory=lambda: {})
    """Each slot's mapped pages, as the plans run so far left them."""
    queued_table: dict[int, int] = field(default_factory=lambda: {})
    """Each slot's mapped page count once every queued plan has run."""
    cells: dict[int, list[int | None]] = field(default_factory=lambda: {})
    """Each page's 4 cells: the token written at each position."""
    page_plans: int = 0
    """Plans that carried page changes."""
    config: abi.CConfig | None = None
    asleep: bool = False
    error: str = ""
    """What the next ERROR event reports through last_error."""

    def open(self, config: abi.CConfig) -> abi.CInfo:
        self.opened = (config.flags, config.mtp_dir)
        self.config = config
        return self._info(config)

    def _info(self, config: abi.CConfig) -> abi.CInfo:
        info = abi.CInfo()
        info.api_version = abi.ABI_VERSION
        info.cards = self.cards
        info.private_prefix_tail = self.private_prefix_tail
        info.slots = config.slots
        info.max_ctx = config.max_ctx
        info.prompt_chunk = self.prompt_chunk
        info.checkpoints = config.checkpoints
        info.max_step_rows = abi.MAX_STEP_SLOTS
        info.image_tokens_max = self.image_tokens_max
        info.image_patch_bytes = self.image_patch_bytes
        info.image_merge = self.image_merge
        self.max_ctx = config.max_ctx
        self.npp = -(-config.max_ctx // 4 // self.cards) * self.cards
        self.kv_pages = -(-config.kv_pages // self.cards) * self.cards if config.kv_pages else config.slots * self.npp
        info.kv_pages = self.kv_pages
        info.pages_per_slot = self.npp
        for i in range(self.cards):
            info.device_bytes[i] = (i + 1) * 1024
            info.copy_bytes_per_s[i] = (i + 1) * 1e9
            info.expert_budget[i] = (i + 1) * 2048
        return info

    def admit(self, slot: int, settings: abi.CSettings, prompt: Sequence[int]) -> None:
        assert slot not in self.slots, "admitted into a used slot"
        assert all(
            slot not in [p.slot for p in q.pieces[: q.npieces]] + list(q.slots[: q.nslots]) + [c.slot for c in pages]
            for q, pages in self.plans
        ), "admitted while a queued plan names the slot"
        self.slots[slot] = _Slot(abi.CSettings.from_buffer_copy(settings), list(prompt))
        self.table[slot] = []
        self.queued_table[slot] = 0

    def admit_images(self, slot: int, images: Sequence[Image]) -> None:
        assert slot in self.slots, "images for a slot not admitted"
        assert not self.slots[slot].tokens, "images after the slot began"
        self.images[slot] = list(images)

    def release(self, slot: int) -> None:
        self.slots.pop(slot, None)
        self.images.pop(slot, None)

    def submit(self, plan: abi.CStepPlan) -> bool:
        if len(self.plans) >= self.queue_limit:
            return False
        pages = [abi.CPageChange.from_buffer_copy(plan.pages[i]) for i in range(plan.npages)]
        for c in pages:
            mapped = self.queued_table.get(c.slot, 0)
            assert c.logical <= mapped < self.npp + 1, f"logical page {c.logical} out of order ({mapped} mapped)"
            if c.page == abi.NO_PAGE:
                self.queued_table[c.slot] = c.logical
                continue
            assert c.page < self.kv_pages, f"page {c.page} past the pool"
            assert c.page % self.cards == c.logical % self.cards, "page on the wrong card"
            assert c.cells < 4
            assert not c.cells or c.source % self.cards == c.page % self.cards, "copied from the wrong card"
            if c.logical == mapped:
                self.queued_table[c.slot] = mapped + 1
        self.plans.append((abi.CStepPlan.from_buffer_copy(plan), pages))
        return True

    def _mapped(self, slot: int) -> int:
        return 4 * len(self.table[slot])

    def _stall(self, slot: int, s: _Slot) -> None:
        if not s.stalled:
            s.stalled = True
            self._emit(abi.CEventKind.STALLED, slot, -1, len(s.tokens))

    def _write(self, slot: int, s: _Slot, tokens: Sequence[int]) -> None:
        for t in tokens:
            pos = len(s.tokens)
            self.cells.setdefault(self.table[slot][pos // 4], [None] * 4)[pos % 4] = t
            s.tokens.append(t)

    def _read(self, slot: int, n: int) -> list[int]:
        """The slot's first n positions, read back through its page table, as attention reads them."""
        out = [self.cells[self.table[slot][pos // 4]][pos % 4] for pos in range(n)]
        assert None not in out, f"slot {slot} reads a cell never written"
        return [t for t in out if t is not None]

    def _apply(self, pages: Sequence[abi.CPageChange]) -> None:
        self.page_plans += bool(pages)
        for c in pages:
            table = self.table[c.slot]
            if c.page == abi.NO_PAGE:
                del table[c.logical :]
                continue
            if c.cells:
                self.cells.setdefault(c.page, [None] * 4)[: c.cells] = self.cells[c.source][: c.cells]
            if c.logical == len(table):
                table.append(c.page)
            else:
                table[c.logical] = c.page
            if c.slot in self.slots:
                self.slots[c.slot].stalled = False

    def _emit(self, kind: abi.CEventKind, slot: int, token: int, value: int) -> None:
        self.events.append(abi.CEvent(kind, slot, token, value))

    def _produce(self, slot: int, s: _Slot) -> None:
        tok = next_token(self._read(slot, len(s.tokens)))
        s.next = tok
        s.generated += 1
        self._emit(abi.CEventKind.TOKEN, slot, tok, len(s.tokens))
        stop = tok in list(s.settings.stop[: s.settings.n_stop])
        if stop or s.generated >= s.settings.max_tokens:
            s.done = True
            self._emit(abi.CEventKind.DONE, slot, tok, abi.CDone.STOP if stop else abi.CDone.LENGTH)

    def _run(self, plan: abi.CStepPlan, pages: Sequence[abi.CPageChange]) -> None:
        self.seq += 1
        self._apply(pages)
        # The core may lend the pool's top pages to the expert cache: no slot the plan runs maps one.
        for slot in {p.slot for p in plan.pieces[: plan.npieces]} | set(plan.slots[: plan.nslots]):
            s = self.slots.get(slot)
            if s is not None and not s.done:
                held = self.table.get(slot, [])
                assert all(p < self.kv_pages - plan.kv_free for p in held), "a slot maps a page the plan calls free"
        pieces = [(p.slot, p.tokens) for p in plan.pieces[: plan.npieces]]
        self.log.append((pieces, list(plan.slots[: plan.nslots])))
        for slot, n in pieces:
            s = self.slots.get(slot)
            if s is None or s.done or len(s.tokens) >= len(s.prompt):
                continue
            pos = len(s.tokens)
            if self._mapped(slot) <= pos:
                self._stall(slot, s)
                continue
            n = min(n or self.prompt_chunk, self.prompt_chunk, len(s.prompt) - pos, self._mapped(slot) - pos)
            self._write(slot, s, s.prompt[pos : pos + n])
            self.timing.append(abi.CTiming(abi.CTimingKind.PROMPT, self.seq, n, 0, 0, 1000 * n))
            self._emit(abi.CEventKind.PROMPT, slot, -1, len(s.tokens))
            if len(s.tokens) == len(s.prompt):
                self._produce(slot, s)
        rows = 0
        for slot in plan.slots[: plan.nslots]:
            s = self.slots.get(slot)
            if s is None or s.done:
                continue
            assert len(s.tokens) >= len(s.prompt), "the core would read the prompt one token per step"
            if self._mapped(slot) <= len(s.tokens):
                self._stall(slot, s)
                continue
            self._write(slot, s, [s.next])
            rows += 1
            s.steps += 1
            self._produce(slot, s)
        if rows:
            self.timing.append(abi.CTiming(abi.CTimingKind.DECODE, self.seq, rows, 0, 0, 10_000_000))
            if self.draft_ns:
                self.timing.append(
                    abi.CTiming(abi.CTimingKind.DRAFT, self.seq, 0, 0, 10_000_000, 10_000_000 + self.draft_ns)
                )
            self.decode_steps += 1
            self.decode_rows += rows
        self._emit(abi.CEventKind.STEP, 0, -1, self.seq)

    def _drain(self) -> None:
        while self.plans:
            self._run(*self.plans.popleft())

    def poll(self, cap: int) -> list[abi.CEvent]:
        if not self.events and self.plans:
            self._run(*self.plans.popleft())
        out: list[abi.CEvent] = []
        while self.events and len(out) < cap:
            out.append(self.events.popleft())
        return out

    def wait(self, timeout_ms: int) -> bool:
        return bool(self.events or self.plans)

    def checkpoint(self, slot: int, checkpoint_id: int) -> None:
        self._drain()
        self.checkpoints[checkpoint_id] = list(self.slots[slot].tokens)

    def restore(self, slot: int, checkpoint_id: int) -> None:
        self._drain()
        s = self.slots[slot]
        ck = self.checkpoints[checkpoint_id]
        assert not s.tokens
        assert len(ck) < len(s.prompt)
        assert s.prompt[: len(ck)] == ck
        s.tokens = list(ck)

    def drop(self, checkpoint_id: int) -> None:
        self.checkpoints.pop(checkpoint_id, None)

    def save_pages(self, pages: Sequence[int], path: str) -> None:
        self._drain()
        Path(path).write_text(json.dumps({"max_ctx": self.max_ctx, "cells": [self.cells.get(p) for p in pages]}))

    def load_pages(self, pages: Sequence[int], path: str) -> None:
        self._drain()
        saved = json.loads(Path(path).read_text())
        if saved["max_ctx"] != self.max_ctx:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, f"{path}: a page file of another context")
        assert len(saved["cells"]) == len(pages)
        for p, cells in zip(pages, saved["cells"], strict=True):
            self.cells[p] = cells

    def save_checkpoint(self, checkpoint_id: int, path: str) -> None:
        Path(path).write_text(json.dumps({"max_ctx": self.max_ctx, "tokens": self.checkpoints[checkpoint_id]}))

    def load_checkpoint(self, checkpoint_id: int, path: str, tokens: int) -> None:
        saved = json.loads(Path(path).read_text())
        if saved["max_ctx"] != self.max_ctx or len(saved["tokens"]) != tokens:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, f"{path}: a checkpoint file of another context or count")
        self.checkpoints[checkpoint_id] = saved["tokens"]

    def read_timing(self, cap: int) -> list[abi.CTiming]:
        out: list[abi.CTiming] = []
        while self.timing and len(out) < cap:
            out.append(self.timing.popleft())
        return out

    def read_stats(self) -> abi.CStats:
        return abi.CStats(up_ns=1_000_000_000, plans=self.seq, steps=self.decode_steps, step_rows=self.decode_rows)

    def slot_stats(self, slot: int) -> abi.CSlotStats:
        s = self.slots.get(slot)
        if s is None:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, "slot_stats: the slot is not admitted")
        return abi.CSlotStats(steps=s.steps)

    def reshard(self, target: abi.CTarget) -> abi.CInfo:
        assert self.config is not None
        assert not self.plans
        assert target.old_pages == self.kv_pages
        if target.workspace == 0:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, "insufficient workspace")
        assert target.cards == target.classes
        assert all(target.ranks[i].pci for i in range(target.cards))
        ids = [target.page_map[p] for p in range(self.kv_pages)]
        self.cells = {ids[p]: data for p, data in self.cells.items() if ids[p] != abi.NO_PAGE}
        for slot in self.slots:
            self.table[slot] = [ids[p] for p in self.table[slot]]
            assert all(
                p < target.pages and p % target.classes == i % target.classes for i, p in enumerate(self.table[slot])
            )
        self.cards = target.cards
        self.config.kv_pages = target.pages
        info = self._info(self.config)
        info.page_classes = target.classes
        info.checkpoint_layout = target.cards
        target.stats.contents.host_bytes = 42
        target.stats.contents.direct_bytes = 37
        target.stats.contents.peer_bytes = 9
        return info

    def sleep(self) -> None:
        assert not self.slots, "asleep with a slot admitted"
        assert not self.plans, "asleep with a plan queued"
        self.checkpoints.clear()
        self.table.clear()
        self.queued_table.clear()
        self.cells.clear()
        self.asleep = True

    def wake(self) -> abi.CInfo:
        assert self.asleep
        assert self.config is not None
        self.asleep = False
        return self._info(self.config)

    def last_error(self) -> str:
        return self.error

    def close(self) -> None:
        pass

    def queue_stuck(self) -> bool:
        return False


def expected(prompt: Sequence[int], n: int) -> list[int]:
    tokens = list(prompt)
    out: list[int] = []
    for _ in range(n):
        out.append(next_token(tokens))
        tokens.append(out[-1])
    return out


@dataclass
class Run:
    core: FakeCore
    engine: NativeEngine
    scheduler: Scheduler
    events: list[protocol.Event] = field(default_factory=lambda: [])

    def add(self, rid: int, prompt: Sequence[int], max_new: int, images: tuple[Image, ...] = ()) -> None:
        gen = protocol.Gen(rid, max_new, tuple(prompt), protocol.Settings(temperature=0))
        self.events += self.scheduler.add(gen, images=images)

    def until_idle(self, limit: int = 10_000) -> None:
        for _ in range(limit):
            if self.scheduler.idle:
                return
            self.events += self.scheduler.tick(0)
        raise AssertionError("the scheduler did not finish")

    def tokens(self, rid: int) -> list[int]:
        return [t for e in self.events if isinstance(e, protocol.Tokens) and e.rid == rid for t in e.ids]

    def done(self, rid: int) -> protocol.Done:
        (d,) = [e for e in self.events if isinstance(e, protocol.Done) and e.rid == rid]
        return d


def make(
    config: OpenConfig | None = None,
    rule: CheckpointRule = every_16k,
    *,
    prompt_chunk: int = 64,
    queue_limit: int = 64,
    options: SchedulerOptions | None = None,
    disk_root: Path | None = None,
) -> Run:
    fake = FakeCore(prompt_chunk=prompt_chunk, queue_limit=queue_limit)
    engine = NativeEngine(core=fake)
    config = replace(config or open_config(), shard_paths=("model.gguf",))
    facts = engine.open(config)
    disk = DiskTier(disk_root, "t", 2**30, facts=facts) if disk_root is not None else None
    return Run(fake, engine, Scheduler(engine, facts, options, rule, disk=disk))


def prompt_of(n: int, seed: int = 0) -> list[int]:
    return [3 + (seed * 7919 + i * 104729) % (VOCAB - 3) for i in range(n)]


def test_live_placement_preserves_pipelined_events_and_queued_work(tmp_path: Path):
    config = open_config(slots=2, context=2048)
    run = make(config, disk_root=tmp_path)
    a, b = Rank("0000:01:00.0"), Rank("0000:02:00.0")
    prompts = [prompt_of(21), prompt_of(900, 1), prompt_of(17, 2)]
    for i, prompt in enumerate(prompts):
        run.add(i, prompt, 48)
    for _ in range(200):
        run.events += run.scheduler.tick(0)
        if run.tokens(0) and not run.tokens(1) and run.core.plans:
            break
    else:
        pytest.fail("no simultaneous prompt and decode plans")
    layouts: list[Path] = []
    for ranks in ((b,), (b, a), (a,), (a, b)):
        state = run.scheduler.state
        target = replace(config, ranks=ranks, max_cards=len(ranks), page_classes=len(ranks))
        mapping, publish = state.remap(target.pages, target.page_classes)
        with pytest.raises(EngineError, match="insufficient workspace"):
            run.engine.reshard(target, mapping, (), 0)
        assert run.engine.info.cards == run.scheduler.facts.cards
        facts = run.engine.reshard(target, mapping, (), 1024)
        assert facts.migration
        assert facts.migration["peak_extra_host_bytes"] == 42
        assert facts.migration["direct_bytes"] == 37
        assert facts.migration["peer_bytes"] == 9
        publish()
        run.scheduler.placed(facts)
        assert run.scheduler.disk is not None
        layouts.append(run.scheduler.disk.dir)
        run.events += run.scheduler.tick(0)
    assert layouts[:2] == layouts[2:]
    assert layouts[0] != layouts[1]
    run.events += run.scheduler.cancel(1)
    seen = run.tokens(1)
    run.until_idle()
    assert run.done(1).finish is protocol.Finish.CANCEL
    assert run.tokens(1) == seen
    for i in (0, 2):
        assert run.done(i).finish is protocol.Finish.LENGTH
        assert run.tokens(i) == expected(prompts[i], 48)
    assert sum(n for pieces, _ in run.core.log for _, n in pieces) <= sum(map(len, prompts))
    for rid in (0, 2):
        assert sum(run.done(rid).pieces) == len(prompts[rid])


def test_ctypes_admission_passes_counted_ids_and_borrows_binary_pixels():
    lib = MagicMock()
    with (
        patch.object(native, "load_library", return_value=lib),
        patch.object(native, "core_layout", return_value=abi.layout()),
    ):
        core = native.CtypesCore()
    lib.engine_admit.return_value = lib.engine_admit_images.return_value = abi.Status.OK
    prompt = (0, 1, 2**31 - 1) * 10_000
    core.admit(1, abi.CSettings(), prompt)
    ids, count = lib.engine_admit.call_args.args[3:]
    assert count == len(prompt)
    assert tuple(ids) == prompt
    with pytest.raises(EngineError, match="int32"):
        core.admit(1, abi.CSettings(), [2**31])
    images = [Image(2, 2, 2, bytes(range(256)) * 12), Image(5, 2, 2, bytes(3072))]
    core.admit_images(1, images)
    packed, count = lib.engine_admit_images.call_args.args[2:]
    assert count == len(images)
    for c, im in zip(packed, images, strict=True):
        address = ctypes.cast(ctypes.c_char_p(im.pixels), ctypes.c_void_p).value
        assert ctypes.cast(c.pixels, ctypes.c_void_p).value == address
        assert ctypes.string_at(c.pixels, len(im.pixels)) == im.pixels


def test_ctypes_events_and_timing_borrow_separate_buffers():
    lib = MagicMock()
    with (
        patch.object(native, "load_library", return_value=lib),
        patch.object(native, "core_layout", return_value=abi.layout()),
    ):
        core = native.CtypesCore()

    def fill(
        ctx: object, buf: ctypes.Array[abi.CEvent] | ctypes.Array[abi.CTiming], cap: int, n: ctypes.c_void_p
    ) -> int:
        assert cap == len(buf)
        ctypes.cast(n, ctypes.POINTER(ctypes.c_uint32))[0] = 1
        return abi.Status.OK

    lib.engine_poll.side_effect = lib.engine_read_timing.side_effect = fill
    (event,) = core.poll(8192)
    (record,) = core.read_timing(8192)
    assert ctypes.addressof(event) == ctypes.addressof(lib.engine_poll.call_args.args[1])
    assert ctypes.addressof(record) == ctypes.addressof(lib.engine_read_timing.call_args.args[1])
    assert ctypes.addressof(event) != ctypes.addressof(record)


def test_one_request_decodes_to_its_length():
    run = make()
    prompt = prompt_of(40)
    run.add(1, prompt, 12)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 12)
    assert run.done(1).finish is protocol.Finish.LENGTH
    assert not [e for e in run.events if isinstance(e, protocol.Error)]


def test_a_long_prompt_goes_in_pieces_of_the_core_chunk_and_never_token_by_token():
    run = make(prompt_chunk=64)
    prompt = prompt_of(300)
    run.add(1, prompt, 5)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 5)
    pieces = [n for plan_pieces, _ in run.core.log for _, n in plan_pieces]
    assert pieces == [64, 64, 64, 64, 44]


def test_two_requests_decode_in_the_same_steps():
    run = make()
    a, b = prompt_of(20, 1), prompt_of(30, 2)
    run.add(1, a, 20)
    run.add(2, b, 20)
    run.until_idle()
    assert run.tokens(1) == expected(a, 20)
    assert run.tokens(2) == expected(b, 20)
    assert any(len(slots) == 2 for _, slots in run.core.log)


def test_eos_ends_a_request():
    run = make()
    prompt = prompt_of(10)
    first = expected(prompt, 3)
    run.add(1, prompt, 50)
    run.engine._stop_ids = (first[2],)  # pyright: ignore[reportPrivateUsage]
    run.until_idle()
    assert run.tokens(1) == first
    assert run.done(1).finish is protocol.Finish.STOP


def test_a_stopped_request_gets_no_more_tokens():
    run = make()
    run.add(1, prompt_of(10), 1000)
    for _ in range(20):
        run.events += run.scheduler.tick(0)
    run.events += run.scheduler.cancel(1)
    seen = len(run.tokens(1))
    run.until_idle()
    assert run.done(1).finish is protocol.Finish.CANCEL
    assert len(run.tokens(1)) == seen


def test_a_slot_used_again_after_a_request_ends():
    run = make(open_config(slots=1))
    a, b = prompt_of(12, 1), prompt_of(9, 2)
    run.add(1, a, 30)
    run.add(2, b, 7)
    run.until_idle()
    assert run.tokens(1) == expected(a, 30)
    assert run.tokens(2) == expected(b, 7)


def test_a_shared_prefix_is_restored_from_a_checkpoint():
    def at_64(prompt: tuple[int, ...]) -> list[tuple[int, bool]]:
        return [(64, True)] if len(prompt) > 64 else []

    run = make(rule=at_64)
    prefix = prompt_of(64, 5)
    a, b = [*prefix, *prompt_of(10, 6)], [*prefix, *prompt_of(7, 7)]
    run.add(1, a, 6)
    run.until_idle()
    run.add(2, b, 6)
    run.until_idle()
    assert run.tokens(1) == expected(a, 6)
    assert run.tokens(2) == expected(b, 6)
    assert run.done(2).reused == 64


def test_a_checkpoint_read_back_from_disk_restores_its_length(tmp_path: Path):
    n = MIN_TOKENS + 6

    def at_n(prompt: tuple[int, ...]) -> list[tuple[int, bool]]:
        return [(n, False)] if len(prompt) > n else []

    prefix = prompt_of(n, 5)
    a, b = [*prefix, *prompt_of(10, 6)], [*prefix, *prompt_of(7, 7)]
    run = make(open_config(context=2048), rule=at_n, disk_root=tmp_path)
    run.add(1, a, 6)
    run.until_idle()
    assert run.scheduler.write_all() == 1
    again = make(open_config(context=2048), rule=at_n, disk_root=tmp_path)
    again.add(2, b, 6)
    again.until_idle()
    assert again.tokens(2) == expected(b, 6)
    assert again.done(2).reused == n

    wrong_ctx = make(open_config(context=4096), rule=at_n, disk_root=tmp_path)
    wrong_ctx.add(3, b, 6)
    wrong_ctx.until_idle()
    assert wrong_ctx.tokens(3) == expected(b, 6)
    assert wrong_ctx.done(3).reused == 0
    assert wrong_ctx.scheduler.disk is not None
    assert len(wrong_ctx.scheduler.disk) == 0


def test_a_prefix_ending_inside_a_page_shares_the_full_pages_and_copies_the_last():
    def at_66(prompt: tuple[int, ...]) -> list[tuple[int, bool]]:
        return [(66, False)] if len(prompt) > 66 else []

    run = make(rule=at_66)
    prefix = prompt_of(66, 5)
    a, b = [*prefix, *prompt_of(10, 6)], [*prefix, *prompt_of(7, 7)]
    run.add(1, a, 6)
    run.add(2, b, 6)
    run.until_idle()
    assert run.tokens(1) == expected(a, 6)
    assert run.tokens(2) == expected(b, 6)
    assert run.done(2).reused == 66
    t1, t2 = run.core.table[0], run.core.table[1]
    assert t1[:16] == t2[:16], "the 16 full pages of the prefix are shared"
    assert t1[16] != t2[16], "the 17th, which holds 2 of the prefix's cells, is copied"


def test_decoding_maps_pages_in_batches():
    run = make()
    prompt = prompt_of(10)
    run.add(1, prompt, 600)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 600)
    assert len(run.core.table[0]) == 153, "610 cells"
    assert run.core.page_plans <= 4, "decode_batch cells at a time"


def test_a_slot_without_pages_stalls_and_resumes():
    run = make(options=SchedulerOptions(decode_lookahead=1, decode_batch=0))
    prompt = prompt_of(8)
    run.add(1, prompt, 40)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 40)
    assert not [e for e in run.events if isinstance(e, protocol.Error)]


def test_pages_on_two_cards_alternate_by_logical_page():
    run = make()
    prompt = prompt_of(50)
    run.add(1, prompt, 30)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 30)
    # FakeCore.submit checks parity for each mapping; both cards must receive pages.
    assert {page % 2 for page in run.core.table[0]} == {0, 1}


def completed_steps(run: Run) -> list[tuple[int, int, int, int]]:
    steps: list[tuple[int, int, int, int]] = []
    wait = run.engine.wait

    def observe(timeout_s: float) -> list[Event]:
        events = wait(timeout_s)
        steps.extend((e.a, e.b, e.t_ns, e.c) for e in events if e.kind is EventKind.STEP_DONE)
        return events

    with patch.object(run.engine, "wait", observe):
        run.until_idle()
    return steps


def test_step_done_carries_the_rows_and_the_time():
    run = make(prompt_chunk=256)
    run.add(1, prompt_of(50), 3)
    run.add(2, prompt_of(100), 3)
    steps = completed_steps(run)
    assert (0, 150, 150_000, 1) in steps, "two pieces, the 50-row one read as windows"
    assert (2, 0, 10_000_000, 0) in steps


def test_step_done_counts_the_draft_pass_after_the_step():
    run = make()
    run.core.draft_ns = 4_000_000
    run.add(1, prompt_of(50), 3)
    assert (1, 0, 14_000_000, 0) in completed_steps(run), "a step's 10 ms and its draft pass's 4 ms"


def test_full_timing_batch_cannot_hide_the_finishing_plans_records():
    run = make()
    run.core.timing.extend(abi.CTiming(abi.CTimingKind.PROMPT, 9999, 100, 0, 0, 10) for _ in range(4096))
    run.add(1, prompt_of(50), 3)
    assert (0, 50, 50_000, 0) in completed_steps(run)
    assert len(run.engine.read_timing()) == 4096
    assert len(run.engine.read_timing()) > 0


def test_late_timing_is_history_only_and_close_starts_a_new_plan_sequence():
    run = make()
    run.core.timing.append(abi.CTiming(abi.CTimingKind.PROMPT, 1, 100, 0, 0, 10))
    run.engine.sleep()
    assert not run.core.timing
    run.scheduler = Scheduler(run.engine, run.engine.wake())
    run.add(1, prompt_of(50), 3)
    assert (0, 50, 50_000, 0) in completed_steps(run)
    run.engine.sleep()
    run.engine.close()
    run.core.seq = 0
    facts = run.engine.open(replace(open_config(), shard_paths=("model.gguf",)))
    assert not len(run.engine.read_timing())
    run.scheduler = Scheduler(run.engine, facts)
    run.add(2, prompt_of(50), 3)
    assert (0, 50, 50_000, 0) in completed_steps(run)


def test_done_carries_the_slots_counters_and_the_queue_wait():
    run = make()
    run.add(1, prompt_of(40), 5)
    run.until_idle()
    done = run.done(1)
    assert done.steps == done.generated - 1 == 4, "the first token comes with the prompt, each later one from a step"
    assert done.queue_ms >= 0
    assert (done.drafts, done.accepted) == (0, 0)


def test_the_engines_stats_are_the_cores():
    run = make()
    assert run.engine.stats().plans == 0
    run.add(1, prompt_of(40), 3)
    run.until_idle()
    stats = run.engine.stats()
    assert stats.plans == run.core.seq > 0
    assert stats.steps == run.core.decode_steps >= 2
    assert stats.up_ns == 1_000_000_000
    assert run.engine.slot_stats(7).steps == 0, "zeros for a slot not admitted"


def test_the_fit_report_compares_the_plan_with_the_native_expert_floor(tmp_path: Path):
    config, plan = setup.open_config(None, plan_options(cards=1, context=4096))
    floor = plan.experts_per_layer
    cached = floor + 30
    core = FakeCore(cards=1)
    info = core.open(abi.CConfig(slots=1, max_ctx=4096))
    info.experts_per_layer = cached
    info.expert_budget[0] = plan.free_per_card
    core.open = lambda config: info
    core.read_stats = lambda: abi.CStats(experts_cached=cached, experts_floor=floor)
    facts = NativeEngine(core=core).open(replace(config, shard_paths=("model.gguf",)))
    rows, notes = report(host.read(tmp_path, affinity={0}), [], plan, 1, facts)
    assert not notes
    assert fit.info(rows)["fit_experts"] == f"-/{floor}/{floor}"
    assert fit.info(rows)["fit_experts_cached"] == f"-/-/{cached}"


def test_multiple_groups_do_not_write_one_working_memory_figure(tmp_path: Path):
    config, plan = setup.open_config(None, plan_options(cards=3, context=4096))
    core = FakeCore(cards=3)
    facts = NativeEngine(core=core).open(replace(config, shard_paths=("model.gguf",)))
    working = tmp_path / "working.json"
    report(
        host.read(tmp_path, affinity={0}), [], plan, 1, replace(facts, expert_budget=plan.card_free), working=working
    )
    assert not working.exists()


def test_the_new_core_counters_reach_the_engines_stats():
    run = make()
    c = abi.CStats(
        draft_passes=7, draft_ns=11, layer_drafts_7=3, layer_accepted_1=2, layer_stop_share=5, swap_rounds_skipped=9
    )
    run.core.read_stats = lambda: c
    stats = run.engine.stats()
    assert (stats.draft_passes, stats.draft_ns, stats.layer_drafts_7) == (7, 11, 3)
    assert (stats.layer_accepted_1, stats.layer_stop_share) == (2, 5)
    assert stats.swap_rounds_skipped == 9


def test_a_full_plan_queue_is_waited_out():
    run = make(queue_limit=1)
    prompt = prompt_of(400)
    run.add(1, prompt, 4)
    run.until_idle()
    assert run.tokens(1) == expected(prompt, 4)


def test_open_refuses_more_slots_than_a_step_decodes():
    engine = NativeEngine(core=FakeCore())
    with pytest.raises(Exception, match="slots"):
        engine.open(replace(open_config(slots=abi.MAX_STEP_SLOTS + 1), shard_paths=("m.gguf",)))


def test_private_tail_requirement_comes_from_the_model_on_open_and_wake():
    engine = NativeEngine(core=FakeCore(private_prefix_tail=True))
    facts = engine.open(replace(open_config(), shard_paths=("m.gguf",)))
    assert facts.private_prefix_tail
    assert Scheduler(engine, facts).state.private_prefix_tail
    engine.sleep()
    assert engine.wake().private_prefix_tail


def test_private_tail_model_cannot_use_an_ordinary_disk_tier(tmp_path: Path):
    engine = NativeEngine(core=FakeCore(private_prefix_tail=True))
    facts = engine.open(replace(open_config(), shard_paths=("m.gguf",)))
    disk = DiskTier(tmp_path, "t", 2**30, facts=replace(facts, private_prefix_tail=False))
    with pytest.raises(EngineError, match=r"--kv-disk.*private prefix tail") as exc:
        Scheduler(engine, facts, disk=disk)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_private_tail_disk_request_opens_a_separate_folder(tmp_path: Path):
    out = io.StringIO()
    status = process.serve(
        NativeEngine(core=FakeCore(private_prefix_tail=True)),
        replace(open_config(), shard_paths=("m.gguf",)),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO("QUIT\n"),
        stdout=out,
        disk=lambda facts: DiskTier(tmp_path, "t", 2**30, facts=facts),
    )
    assert status == 0
    assert "READY " in out.getvalue()
    assert (tmp_path / "t-next").is_dir()
    assert not (tmp_path / "t").exists()


def test_private_tail_request_is_rejected_at_open_if_unsupported():
    engine = NativeEngine(core=FakeCore())
    config = replace(open_config(), shard_paths=("m.gguf",), private_prefix_tail=True)
    with pytest.raises(EngineError, match="private prefix") as exc:
        engine.open(config)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT
    assert not engine.open(replace(config, private_prefix_tail=False)).private_prefix_tail


def test_the_facts_fit_the_protocols_info_line():
    engine = NativeEngine(core=FakeCore())
    facts = engine.open(replace(open_config(), shard_paths=("m.gguf",)))
    protocol.Info({"version": facts.version, "cards": str(facts.cards)}).encode()


def test_admit_passes_min_p_and_the_penalties_to_the_core():
    run = make()
    run.engine.admit(0, SlotSettings(0.7, 0.9, 20, 0.05, 64, 1.1, 0.25, 0.5, 7, 4), tuple(prompt_of(8)))
    c = run.core.slots[0].settings
    assert (c.min_p, c.penalty_last_n, c.penalty_repeat, c.penalty_freq, c.penalty_present) == pytest.approx(
        (0.05, 64, 1.1, 0.25, 0.5)
    )


def test_open_asks_for_swaps_and_drafting_but_with_adr_0016s_switches():
    fake = FakeCore()
    NativeEngine(core=fake).open(replace(open_config(), shard_paths=("m.gguf",), draft_dir="/models/mtp"))
    assert fake.opened == (abi.ConfigFlag.SWAPS | abi.ConfigFlag.SHARE_KV, b"/models/mtp")
    fake = FakeCore()
    NativeEngine(core=fake).open(replace(open_config(), shard_paths=("m.gguf",), deterministic=True))
    assert fake.opened == (0, None)


@pytest.mark.parametrize("experts", [0, 17])
def test_expert_limit_reaches_plan_and_core(monkeypatch: pytest.MonkeyPatch, experts: int):
    fake = FakeCore()

    def open_native(_engine: object, config: OpenConfig, **_kwargs: object) -> int:
        assert config.experts_cached == 48 * experts
        NativeEngine(core=fake).open(replace(config, shard_paths=("m.gguf",)))
        assert fake.config is not None
        assert fake.config.flags == abi.ConfigFlag.SWAPS | abi.ConfigFlag.EXPERTS_SET
        assert fake.config.experts_per_layer == experts
        return 0

    monkeypatch.setattr(process, "serve", open_native)
    args = ["--backend", "mock", "--arch", "qwen4exp", "--experts", str(experts)]
    assert process.main(args) == 0


@pytest.mark.parametrize("limit", [None, 20.5])
def test_card_memory_reaches_the_core_without_changing_reserve(monkeypatch: pytest.MonkeyPatch, limit: float | None):
    fake = FakeCore()

    def open_native(_engine: object, config: OpenConfig, **_kwargs: object) -> int:
        NativeEngine(core=fake).open(replace(config, shard_paths=("m.gguf",)))
        assert fake.config is not None
        assert fake.config.reserve_bytes == 0
        assert fake.config.card_memory_bytes == (round(limit * 2**30) if limit is not None else 0)
        return 0

    monkeypatch.setattr(process, "serve", open_native)
    args = ["--backend", "mock", "--arch", "qwen4exp"]
    assert process.main([*args, "--card-memory", str(limit)] if limit is not None else args) == 0


@pytest.mark.parametrize("limit", [-1, 1 << 64])
def test_invalid_card_memory_never_wraps(limit: int):
    fake = FakeCore()
    with pytest.raises(EngineError, match="card_memory_bytes") as error:
        NativeEngine(core=fake).open(replace(open_config(), shard_paths=("m.gguf",), card_memory_bytes=limit))
    assert error.value.code is ErrorCode.INVALID_ARGUMENT
    assert fake.config is None


@pytest.mark.parametrize("fixed", [False, True])
def test_fixed_work_option_reaches_the_core(monkeypatch: pytest.MonkeyPatch, fixed: bool):
    fake = FakeCore()

    def open_native(_engine: object, config: OpenConfig, **_kwargs: object) -> int:
        assert config.fixed_work is fixed, "engine option did not reach OpenConfig"
        NativeEngine(core=fake).open(replace(config, shard_paths=("m.gguf",)))
        assert bool(fake.opened[0] & abi.ConfigFlag.FIXED_WORK) is fixed, "wrong native fixed-work flag"
        return 0

    # Plan without a model file or card discovery, then pass the process's config to the native adapter.
    monkeypatch.setattr(process, "serve", open_native)
    args = ["--backend", "mock", "--arch", "qwen4exp"]
    assert process.main([*args, "--fixed-work"] if fixed else args) == 0


def test_open_config_keeps_the_positional_private_prefix_tail():
    required = (("m.gguf",), (), 1, 4096, 1024, 4, 0, 0, 0, (EOS,), VOCAB)
    config = OpenConfig(*required, False, False, "", "", False, 0, False, 0, 0, 0, None, 0, False, True)
    assert config.private_prefix_tail is True
    assert config.prompt_chunk == 0


@pytest.mark.parametrize(("chunk", "drafts"), [(-64, 0), (1 << 32, 0), (65, 0), (0, -1), (0, 8), (0, (1 << 32) + 1)])
def test_invalid_open_limits_never_reach_the_core(chunk: int, drafts: int):
    fake = FakeCore()
    config = replace(open_config(), shard_paths=("m.gguf",), prompt_chunk=chunk, draft_max=drafts)
    with pytest.raises(EngineError, match="prompt_chunk" if chunk else "draft_max") as error:
        NativeEngine(core=fake).open(config)
    assert error.value.code is ErrorCode.INVALID_ARGUMENT
    assert fake.config is None


def test_open_asks_for_the_arena_in_reserved_huge_pages():
    fake = FakeCore()
    NativeEngine(core=fake).open(
        replace(open_config(), shard_paths=("m.gguf",), deterministic=True, hugetlb_arena=True)
    )
    assert fake.opened == (abi.ConfigFlag.HUGETLB, None)


def test_serve_reports_routing_profile_creation_failure(monkeypatch: pytest.MonkeyPatch):
    def unavailable(name: str) -> int:
        raise OSError("no file descriptors")

    monkeypatch.setattr(os, "memfd_create", unavailable, raising=False)
    config = replace(open_config(), shard_paths=("m.gguf",), routing_profile=b"placement\n")
    out = io.StringIO()
    engine = NativeEngine(core=FakeCore())
    status = process.serve(engine, config, rule=every_16k, options=SchedulerOptions(), stdin=io.StringIO(), stdout=out)
    assert status == 1
    (line,) = out.getvalue().splitlines()
    assert protocol.parse_event(line) == protocol.Error(None, "open failed: IO: routing profile: no file descriptors")


@pytest.mark.parametrize("failure", ["create", "write", "flush", "cleanup"])
def test_routing_profile_io_failure(monkeypatch: pytest.MonkeyPatch, failure: str):
    monkeypatch.delattr(os, "memfd_create", raising=False)
    create = MagicMock()
    profile = create.return_value
    profile.__enter__.return_value = profile
    profile.name = "/dev/shm/profile"
    operation = {"create": create, "write": profile.write, "flush": profile.flush, "cleanup": profile.__exit__}
    operation[failure].side_effect = OSError("profile I/O failed")
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", create)
    fake = FakeCore()
    config = replace(open_config(), shard_paths=("m.gguf",), routing_profile=b"placement\n")
    with patch.object(fake, "close") as close, pytest.raises(EngineError, match="profile I/O failed") as error:
        NativeEngine(core=fake).open(config)
    assert error.value.code is ErrorCode.IO
    if failure == "cleanup":
        assert fake.config is not None
        close.assert_called_once_with()
    else:
        assert fake.config is None
        close.assert_not_called()


@pytest.mark.parametrize("fallback", [False, True])
def test_routing_profile_reaches_core_only_during_open(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fallback: bool):
    if fallback:
        monkeypatch.delattr(os, "memfd_create", raising=False)
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))

    class ProfileCore(FakeCore):
        def open(self, config: abi.CConfig) -> abi.CInfo:
            assert config.max_cards == 1
            assert config.prompt_chunk == 128
            assert config.draft_max == 7
            assert config.draft_min_p == 0  # let the provider select its floor and adaptive stopping
            assert (config.flags & (abi.ConfigFlag.SWAPS | abi.ConfigFlag.SHARE_KV)) == (
                abi.ConfigFlag.SWAPS | abi.ConfigFlag.SHARE_KV
            )
            self.path = Path(config.routing_profile.decode())
            assert self.path.read_bytes() == b"placement\n"
            return super().open(config)

    fake = ProfileCore()
    config = replace(
        open_config(),
        shard_paths=("model.safetensors",),
        max_cards=1,
        prompt_chunk=128,
        draft_max=7,
        routing_profile=b"placement\n",
    )
    NativeEngine(core=fake).open(config)
    assert not fake.path.exists()


def test_sleep_and_wake_give_the_same_tokens_after():
    run = make()
    prompt = prompt_of(70)
    run.add(1, prompt, 8)
    run.until_idle()
    run.engine.sleep()
    assert run.core.asleep
    with pytest.raises(EngineError, match="asleep"):
        run.engine.admit(0, GREEDY, (1, 2))
    facts = run.engine.wake()
    run.scheduler = Scheduler(run.engine, facts)
    run.add(2, prompt, 8)
    run.until_idle()
    assert run.tokens(2) == run.tokens(1) == expected(prompt, 8)


def test_sleep_refuses_an_admitted_slot():
    run = make()
    run.engine.admit(0, GREEDY, (5, 6, 7))
    with pytest.raises(EngineError, match="admitted"):
        run.engine.sleep()


def test_a_core_error_logs_what_the_core_said(caplog: pytest.LogCaptureFixture):
    run = make()
    run.core.error = "card 1 did not finish a list in 60 s"
    run.core.events.append(abi.CEvent(kind=abi.CEventKind.ERROR, value=1))
    with caplog.at_level("ERROR"):
        events = run.engine.poll()
    assert [e.kind for e in events] == [EventKind.ERROR]
    assert "core error 1: card 1 did not finish a list in 60 s" in caplog.text


def test_cpu_level_takes_the_first_level_the_cpu_has(tmp_path: Path) -> None:
    (tmp_path / native.LEVELS_FILE).write_text(
        "zen4\tsse4_2 avx avx2 avx512f avx512_bf16\nhaswell\tsse4_2 avx avx2\nsse42\tsse4_2\nx64\t\n"
    )
    assert native.cpu_level(tmp_path, frozenset(["fpu", "sse4_2", "avx", "avx2", "avx512f", "avx512_bf16"])) == "zen4"
    assert native.cpu_level(tmp_path, frozenset(["fpu", "sse4_2", "avx", "avx2", "avx_vnni"])) == "haswell"
    assert native.cpu_level(tmp_path, frozenset({"fpu"})) == "x64"
    assert native.cpu_level(tmp_path / "missing", frozenset({"fpu"})) is None


def test_open_passes_max_cards_and_reads_eight_card_info() -> None:
    fake = FakeCore(cards=abi.MAX_CARDS)
    facts = NativeEngine(core=fake).open(replace(open_config(), shard_paths=("m.gguf",), max_cards=abi.MAX_CARDS))
    assert fake.config is not None
    assert fake.config.max_cards == abi.MAX_CARDS
    assert facts.cards == abi.MAX_CARDS
    assert facts.vram_used == tuple((i + 1) * 1024 for i in range(abi.MAX_CARDS))
    assert facts.copy_bytes_per_s == tuple((i + 1) * 1e9 for i in range(abi.MAX_CARDS))
    assert facts.expert_budget == tuple((i + 1) * 2048 for i in range(abi.MAX_CARDS))


def test_open_refuses_more_than_max_cards() -> None:
    fake = FakeCore()
    with pytest.raises(EngineError, match=r"vLLM.*SGLang") as exc:
        NativeEngine(core=fake).open(replace(open_config(), shard_paths=("m.gguf",), max_cards=abi.MAX_CARDS + 1))
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT
    assert "ZE_AFFINITY_MASK" in str(exc.value)


def test_open_wires_hugetlb_kv_and_checkpoint_budgets_and_reads_facts() -> None:
    fake = FakeCore()
    cfg = replace(
        open_config(),
        shard_paths=("m.gguf",),
        hugetlb_arena=True,
        kv_hugetlb=6 * 2**30,
        checkpoint_hugetlb=2**30,
        hugetlb_vision=True,
        huge_fallback_bytes=0,
    )
    orig_open = fake.open

    def open_with_facts(c: abi.CConfig) -> abi.CInfo:
        info = orig_open(c)
        info.arena_huge_bytes = 8 * 2**30
        info.kv_huge_bytes = 5_700_000_000
        info.checkpoint_huge_bytes = 400_000_000
        info.huge_pages_mapped_bytes = 15 * 2**30
        return info

    fake.open = open_with_facts  # type: ignore[method-assign]
    facts = NativeEngine(core=fake).open(cfg)
    assert fake.config is not None
    assert fake.config.kv_huge_bytes == 6 * 2**30
    assert fake.config.checkpoint_huge_bytes == 2**30
    assert fake.config.flags & abi.ConfigFlag.HUGETLB_VISION
    assert fake.config.flags & abi.ConfigFlag.LIMIT_HUGE_FALLBACK
    assert fake.config.huge_fallback_bytes == 0
    assert facts.arena_huge_bytes == 8 * 2**30
    assert facts.kv_huge_bytes == 5_700_000_000
    assert facts.checkpoint_huge_bytes == 400_000_000
    assert facts.huge_pages_mapped_bytes == 15 * 2**30


def test_native_image_layout_comes_from_the_encoder():
    core = FakeCore(image_patch_bytes=588, image_merge=3)
    engine = NativeEngine(core=core)
    layout = protocol.ImageLayout(side=14, merge=3)
    assert engine.open(replace(open_config(), shard_paths=("m.gguf",))).image_layout == layout
    with pytest.raises(EngineError, match="image layout"):
        engine.admit(0, GREEDY, (9,), (Image(0, 2, 2, bytes(4 * 768)),))
    image = Image(0, 3, 3, bytes(9 * 588), layout=layout)
    engine.admit(0, GREEDY, (9,), (image,))
    assert core.images[0] == [image]
    engine.close()


@pytest.mark.parametrize(("patch", "merge"), [(0, 2), (769, 2), (768, 0)])
def test_native_refuses_invalid_image_layout(patch: int, merge: int):
    engine = NativeEngine(core=FakeCore(image_patch_bytes=patch, image_merge=merge))
    with pytest.raises(EngineError, match="encoder patch layout"):
        engine.open(replace(open_config(), shard_paths=("m.gguf",)))
