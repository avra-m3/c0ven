"""Opt-in native placement round trips and useful expert residency (TESTING.md)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import NamedTuple

import pytest

import protocol
from frontend.engine_client import EngineClient


@pytest.mark.gpu
@pytest.mark.model
def test_either_survivor_with_active_requests() -> None:
    model = os.environ.get("ENGINE_RESHARD_MODEL")
    if not model:
        pytest.skip("set ENGINE_RESHARD_MODEL and select two cards with ENGINE_GPUS")
    a, b = os.environ["ENGINE_GPUS"].lower().split(",")
    asyncio.run(_exercise(model, a, b))


def _client(model: str) -> EngineClient:
    return EngineClient(
        [
            sys.executable,
            "-m",
            "engine",
            "--model",
            model,
            "--slots",
            "2",
            "--context",
            "4096",
            "--no-draft",
            "--no-vision",
            "--ngram-ram",
            "off",
            "--hugepages",
            "--deterministic",
        ]
    )


async def _exercise(model: str, a: str, b: str) -> None:
    client = _client(model)
    ready = asyncio.Event()

    async def stream(i: int) -> None:
        ids: list[int] = []
        terminal = 0
        prompt = (*range(256), 400 + i)
        async for event in client.generate(prompt, 64, protocol.Settings(temperature=0.0)):
            assert not isinstance(event, protocol.Error), event
            if isinstance(event, protocol.Tokens):
                ids.extend(event.ids)
                ready.set()
            if isinstance(event, protocol.Done):
                assert ids
                assert event.generated == len(ids)
                assert event.prompt == len(prompt)
                terminal += 1
        assert terminal == 1

    try:
        await client.start()
        async with asyncio.TaskGroup() as tasks:
            for i in range(3):
                tasks.create_task(stream(i))
            await asyncio.wait_for(ready.wait(), 120)
            assert client.busy == 3
            for devices in ((b,), (b, a), (a,), (a, b)):
                reports: list[protocol.Placement] = []
                await client.reshard(protocol.Reshard(devices), reports.append)
                assert [e.phase for e in reports] == ["draining", "committed"], reports
                assert reports[-1].data["release_confirmed"]
                assert [r["pci"] for r in json.loads(client.info["placement"])] == list(devices)
        assert client.state.starts == 1
    finally:
        await client.close()


class _Share(NamedTuple):
    limit: int
    widths: tuple[int, ...]
    cached: int
    host: int


def _shares(client: EngineClient, devices: tuple[str, str]) -> dict[str, _Share]:
    left, right = json.loads(client.info["placement"])
    assert (left["pci"], right["pci"]) == devices
    assert left["group"] == right["group"]
    assert left["layers_first"] == right["layers_first"] == 0
    assert left["layers_end"] == right["layers_end"] > 0
    if "staged_ff_first" in left or "staged_ff_first" in right:
        for own, peer in ((left, right), (right, left)):
            assert own["staged_ff_first"] == peer["ff_first"]
            assert own["staged_ff_end"] == peer["ff_end"]
    axes = ("ff", "keys", "q", "kv", "vocab")
    for axis in axes:
        start, end = f"{axis}_first", f"{axis}_end"
        assert left[start] == 0
        if axis == "kv" and right[start] == 0:
            assert left[end] == right[end]  # replicated KV
        else:
            assert left[end] == right[start]
    return {
        r["pci"]: _Share(
            r["limit"],
            tuple(r[f"{k}_end"] - r[f"{k}_first"] for k in axes),
            r["expert_bytes"],
            r["host_expert_bytes"],
        )
        for r in (left, right)
    }


@pytest.mark.gpu
@pytest.mark.model
def test_mixed_pair_keeps_more_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    model = os.environ.get("ENGINE_RESHARD_MIXED_MODEL")
    if not model:
        pytest.skip("set ENGINE_RESHARD_MIXED_MODEL and select a pair with unequal memory budgets")
    a, b = (s.strip() for s in os.environ["ENGINE_GPUS"].split(","))
    monkeypatch.setenv("ENGINE_EQUAL_SPLIT", "1")
    equal = asyncio.run(_pair(model, a, b, reverse=False))
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT")
    mixed = asyncio.run(_pair(model, a, b, reverse=True))
    large, small = sorted((a, b), key=lambda d: mixed[d].limit, reverse=True)
    assert mixed[large].limit > mixed[small].limit
    assert all(mixed[d].limit == equal[d].limit for d in (a, b))
    assert equal[a].widths == equal[b].widths
    assert mixed[large].widths != mixed[small].widths
    assert tuple(x + y for x, y in zip(mixed[a].widths, mixed[b].widths, strict=True)) == tuple(
        2 * x for x in equal[a].widths
    )
    assert mixed[large].cached > equal[large].cached
    gain = sum(mixed[d].cached - equal[d].cached for d in (a, b))
    assert gain > 0
    assert gain == sum(equal[d].host - mixed[d].host for d in (a, b))


async def _pair(model: str, a: str, b: str, *, reverse: bool) -> dict[str, _Share]:
    client = _client(model)
    try:
        await client.start()
        initial = _shares(client, (a, b))
        orders = ((a, b), (b, a), (a, b)) if reverse else ((a, b),)
        for i, order in enumerate(orders):
            if i:
                reports: list[protocol.Placement] = []
                await client.reshard(protocol.Reshard(order), reports.append)
                assert [e.phase for e in reports] == ["draining", "committed"], reports
                assert _shares(client, order) == initial
            prompt = tuple(range(128 + i, 256))
            events = [e async for e in client.generate(prompt, 8, protocol.Settings(temperature=0.0))]
            assert isinstance(events[-1], protocol.Done), events
            assert events[-1].generated == sum(len(e.ids) for e in events if isinstance(e, protocol.Tokens)) > 0
        assert client.state.starts == 1
        return initial
    finally:
        await client.close()
