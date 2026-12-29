"""Opt-in native placement round trip. Both single-card placements must fit (TESTING.md)."""

from __future__ import annotations

import asyncio
import json
import os
import sys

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


async def _exercise(model: str, a: str, b: str) -> None:
    client = EngineClient(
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
