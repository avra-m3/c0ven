"""The front end's engine client against a real engine process with the mock backend."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import httpx
import pytest

import protocol
from frontend import engine_client
from frontend.app import create_app
from frontend.engine_client import EngineClient, EngineUnavailable, SleepMode
from frontend.images import PromptImage
from frontend.model import Model

ARGV = [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", "--slots", "2", "--context", "4096"]
SETTINGS = protocol.Settings(temperature=0.0)


async def run(client: EngineClient, prompt: tuple[int, ...], max_new: int) -> list[protocol.Event]:
    return [e async for e in client.generate(prompt, max_new, SETTINGS)]


def tokens(events: list[protocol.Event]) -> list[int]:
    return [t for e in events if isinstance(e, protocol.Tokens) for t in e.ids]


# The target cannot be sized until another request has arrived, decoded and been cancelled.
WAIT_FOR_CANCEL = """
import sys, threading
import protocol
from engine import process
done = threading.Event()
cancel = process.Scheduler.cancel
def stop(self, rid):
    result = cancel(self, rid)
    done.set()
    return result
class Held(process.placement.Controller):
    def prepare(self, request):
        if not done.wait(8):
            return protocol.Placement("failed", {"error": "planning blocked a new request or its STOP"})
        return super().prepare(request)

process.Scheduler.cancel = stop
process.placement.Controller = Held
sys.exit(process.main())
"""


def test_requests_and_cancellation_pass_a_pending_plan(monkeypatch: pytest.MonkeyPatch):
    a, b = "0000:01:00.0", "0000:02:00.0"
    monkeypatch.setenv("ENGINE_GPUS", f"{a},{b}")

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", WAIT_FOR_CANCEL, *ARGV[3:], "--realtime"])
        await client.start()
        replies: list[protocol.Placement] = []
        pending = asyncio.create_task(client.reshard(protocol.Reshard((b,)), replies.append))
        try:
            await asyncio.sleep(0)  # RESHARD precedes GEN in the pipe.
            stream = client.generate((1, 2, 3), 3000, SETTINGS)
            async for event in stream:
                if isinstance(event, protocol.Tokens):
                    break
            await stream.aclose()
            await asyncio.wait_for(pending, 15)
            assert [r.phase for r in replies] == ["draining", "committed"], replies
            assert tokens(await run(client, (1, 2, 3), 4))
            assert client.state.starts == 1
        finally:
            await client.close()

    asyncio.run(main())


@pytest.mark.parametrize("cancel", [False, True])
def test_abandoned_reshard_releases_lock_and_discards_child(cancel: bool):
    child = """
import sys, time
print("READY 4096 2", flush=True)
if sys.stdin.readline().startswith("RESHARD "):
    print("PLACEMENT draining {}", flush=True)
    time.sleep(30)
"""

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", child])
        try:
            await client.start()
            client.start_timeout_s = 5 if cancel else 0.25
            draining = asyncio.Event()
            target = protocol.Reshard(("0000:01:00.0",))
            task = asyncio.create_task(client.reshard(target, lambda _: draining.set()))
            async with asyncio.timeout(5):
                await draining.wait()
                if cancel:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    with pytest.raises(EngineUnavailable, match="did not reshard"):
                        await task
                assert not client.alive
                client.start_timeout_s = 5
                await client.start()
                assert client.state.starts == 2
        finally:
            await client.close()

    asyncio.run(main())


def test_interleaved_request_and_control_replies():
    # Hold all replies until the request, stats and change have reached the same child.
    child = """
import sys
print("READY 4096 2", flush=True)
lines = [sys.stdin.readline().split() for _ in range(3)]
rid = next(line[1] for line in lines if line[0] == "GEN")
print(f"PP {rid} 2 3 0.125")
print('PLACEMENT draining {}')
print(f"T {rid} 7,8")
print("STATS count=1")
print(f"ERR {rid} request failed")
print('PLACEMENT failed {"error":"cannot fit"}', flush=True)
assert sys.stdin.readline().strip() == "QUIT"
"""

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", child])
        await client.start()
        replies: list[protocol.Placement] = []
        try:
            async with asyncio.timeout(10):
                events, stats, _ = await asyncio.gather(
                    run(client, (1, 2, 3), 8),
                    client.stats(),
                    client.reshard(protocol.Reshard(("0000:01:00.0",)), replies.append),
                )
            assert events == [
                protocol.Progress(1, 2, 3, 0.125),
                protocol.Tokens(1, (7, 8)),
                protocol.Error(1, "request failed"),
            ]
            assert replies == [
                protocol.Placement("draining", {}),
                protocol.Placement("failed", {"error": "cannot fit"}),
            ]
            assert stats == {"count": "1"}
            assert client.alive
        finally:
            await client.close()

    asyncio.run(main())


def test_generate_two_at_once():
    async def main() -> None:
        client = EngineClient(ARGV)
        await client.start()
        assert (client.max_context, client.slots) == (4096, 2)
        assert client.info["backend"] == "mock"
        a, b = await asyncio.gather(run(client, (1, 2, 3), 8), run(client, (4, 5, 6, 7), 8))
        for events in (a, b):
            done = events[-1]
            assert isinstance(done, protocol.Done)
            assert done.generated == len(tokens(events)) > 0
        again = await run(client, (1, 2, 3), 8)
        assert tokens(again) == tokens(a), "greedy, so the same prompt gives the same tokens"
        assert client.busy == 0
        await client.close()
        assert not client.alive

    asyncio.run(main())


def test_stats_answer_without_starting_the_engine():
    async def main() -> None:
        client = EngineClient(ARGV)
        assert await client.stats() == {}, "no child runs, and none is started for it"
        assert not client.alive
        events = await run(client, (1, 2, 3), 4)
        done = events[-1]
        assert isinstance(done, protocol.Done)
        assert done.steps == done.generated - 1 == 3
        assert done.queue_ms >= 0
        stats = await client.stats()
        assert int(stats["plans"]) > 0
        assert int(stats["steps"]) >= 3
        assert stats["waiting"] == "0"
        assert float(stats["decode_ms"]) > 0
        await client.close()

    asyncio.run(main())


def test_leaving_early_stops_the_request():
    async def main() -> None:
        client = EngineClient(ARGV)
        alone = await run(client, (9, 9, 9), 4)
        events = client.generate((1, 2, 3), 3000, SETTINGS)
        async for event in events:
            if isinstance(event, protocol.Tokens):
                break
        await events.aclose()
        assert client.busy == 0
        after = await run(client, (9, 9, 9), 4)
        assert tokens(after) == tokens(alone), "no line of the stopped request reaches a later one"
        await client.close()

    asyncio.run(main())


@pytest.mark.parametrize("stage", ["waiting", "staging", "draining"])
def test_only_a_written_request_gets_a_stop(stage: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # STATS releases the terminal reply, so the test can inspect the image while STOP is pending.
    child = """
print("READY 4096 2", flush=True)
seen = []
while (line := input()) != "STATS":
    command, rid, *_ = line.split()
    seen.append(command + rid)
    if command == "STOP":
        print("INFO stop=" + rid, flush=True)
print("STATS seen=" + (",".join(seen) or "none"), flush=True)
if seen:
    print("ERR 1 cancelled", flush=True)
input()
"""
    fds: list[int] = []

    def memfd(_name: str, _flags: int) -> int:
        if fds:
            raise OSError("second image")
        fds.append(os.open(tmp_path / "pixels", os.O_CREAT | os.O_RDWR))
        return fds[0]

    monkeypatch.setattr(os, "memfd_create", memfd, raising=False)
    monkeypatch.setattr(os, "MFD_CLOEXEC", 0, raising=False)
    pixels = bytes(4 * protocol.IMAGE_LAYOUT.patch_bytes)
    images = [PromptImage(i, 2, 2, pixels) for i in range(2 if stage == "staging" else 1)]

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", child])
        await client.start()
        stream = client.generate((1, 2, 3), 4, SETTINGS, images)
        try:
            if stage == "staging":
                with pytest.raises(OSError, match="second image"):
                    await anext(stream)
            elif stage == "waiting":
                async with client._write_lock:  # pyright: ignore[reportPrivateUsage]
                    pending = asyncio.create_task(anext(stream))
                    await asyncio.sleep(0)
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
            else:
                process = client._process  # pyright: ignore[reportPrivateUsage]
                assert process is not None
                assert process.stdin is not None
                draining = asyncio.Event()

                async def pause() -> None:
                    draining.set()
                    await asyncio.Event().wait()

                with monkeypatch.context() as patch:
                    patch.setattr(process.stdin, "drain", pause)
                    pending = asyncio.create_task(anext(stream))
                    await asyncio.wait_for(draining.wait(), 5)
                    pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                stop = await asyncio.wait_for(client._control.get(), 5)  # pyright: ignore[reportPrivateUsage]
                assert stop == protocol.Info({"stop": "1"})
                assert os.pread(fds[0], len(pixels), 0) == pixels
            if stage != "draining":
                assert not client._queues  # pyright: ignore[reportPrivateUsage]
        finally:
            stats = await client.stats()
            await client.close()
        assert stats == {"seen": "IMG1,GEN1,STOP1" if stage == "draining" else "none"}
        assert not client._queues  # pyright: ignore[reportPrivateUsage]
        assert client.busy == 0
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fds[0])

    asyncio.run(main())


def test_a_dead_engine_fails_its_requests_and_restarts():
    async def main() -> None:
        client = EngineClient([*ARGV, "--realtime"])
        await client.start()
        process = client._process  # pyright: ignore[reportPrivateUsage]
        assert process is not None

        async def kill_soon() -> None:
            await asyncio.sleep(0.2)
            process.kill()

        events, _ = await asyncio.gather(run(client, (1, 2, 3), 3000), kill_soon())
        assert isinstance(events[-1], protocol.Error)
        assert "exited" in events[-1].message
        assert not client.alive
        events = await run(client, (1, 2, 3), 4)
        assert isinstance(events[-1], protocol.Done)
        assert client.state.starts == 2
        await client.close()

    asyncio.run(main())


# A child that fails its first request and then never exits, as an engine waiting on a stuck queue would.
FAILS_AND_STAYS = """
import sys, time
print("READY 4096 2", flush=True)
sys.stdin.readline()
print("ERR - card 0 did not finish a list in 60 s", flush=True)
time.sleep(10)
"""


def test_a_child_that_fails_and_stays_is_killed_and_its_requests_fail(monkeypatch: pytest.MonkeyPatch, model: Model):
    monkeypatch.setattr(engine_client, "FAILED_EXIT_S", 1.0)

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", FAILS_AND_STAYS])
        await client.start()
        process = client._process  # pyright: ignore[reportPrivateUsage]
        assert process is not None
        async with asyncio.timeout(30):
            request = asyncio.create_task(run(client, (1, 2, 3), 4))
            fatal = await client._control.get()  # pyright: ignore[reportPrivateUsage]
            assert isinstance(fatal, protocol.Error)
            transport = httpx.ASGITransport(app=create_app(model, client))
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
                assert (await api.get("/health")).status_code == 503
                body = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
                assert (await api.post("/v1/chat/completions", json=body)).status_code == 503
            with pytest.raises(EngineUnavailable):
                await client.wake()
            assert await client.stats() == {}
            assert client.alive
            events = await request
            assert isinstance(events[-1], protocol.Error)
            assert "exited" in events[-1].message
            assert process.returncode == -signal.SIGKILL
            client.argv = ARGV
            try:
                await client.start()
                assert client.status == "ready"
                restarted = await run(client, (1, 2, 3), 4)
                assert isinstance(restarted[-1], protocol.Done)
            finally:
                await client.close()

    asyncio.run(main())


@pytest.mark.parametrize("waking", [False, True])
def test_cancelled_control_does_not_leave_an_unconfirmed_child(waking: bool):
    child = "print('READY 4096 2', flush=True); "
    if waking:
        child += "input(); print('ASLEEP 0', flush=True); "
    child += "input(); input()"

    async def main() -> None:
        client = EngineClient([sys.executable, "-c", child])
        await client.start()
        process = client._process  # pyright: ignore[reportPrivateUsage]
        assert process is not None
        try:
            if waking:
                await client.sleep(0)
            pending = asyncio.create_task(client.wake()) if waking else asyncio.create_task(client.sleep(0))
            await asyncio.sleep(0)
            assert client.status == ("loading" if waking else "sleeping")
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert client.asleep
            assert process.returncode == -signal.SIGKILL
        finally:
            await client.close()

    asyncio.run(main())


def test_asleep_no_request_starts_the_engine_and_a_wake_gives_the_same_tokens():
    """Mode keep: the child stays, SLEEP gives the cards back, WAKE loads them."""

    async def main() -> None:
        client = EngineClient(ARGV)
        await client.start()
        before = await run(client, (1, 2, 3), 8)
        process = client._process  # pyright: ignore[reportPrivateUsage]
        ms = await client.sleep(0)
        assert ms >= 0
        assert (client.status, client.alive) == ("asleep", True)
        with pytest.raises(EngineUnavailable, match="asleep"):
            await run(client, (1, 2, 3), 8)
        info = await client.wake()
        assert client.status == "ready"
        assert "load_s" in info
        assert client._process is process, "the same child, woken"  # pyright: ignore[reportPrivateUsage]
        assert tokens(await run(client, (1, 2, 3), 8)) == tokens(before)
        assert client.state.starts == 1
        await client.close()

    asyncio.run(main())


@pytest.mark.parametrize(
    ("mode", "drain_ms", "max_new", "finish"),
    [
        (SleepMode.KEEP, 30_000, 20, protocol.Finish.LENGTH),
        (SleepMode.EXIT, 30_000, 20, protocol.Finish.LENGTH),
        (SleepMode.KEEP, 50, 3000, protocol.Finish.CANCEL),
    ],
)
def test_sleep_drains_or_cancels_a_running_request(
    mode: SleepMode, drain_ms: int, max_new: int, finish: protocol.Finish
):
    async def main() -> None:
        client = EngineClient([*ARGV, "--realtime"], mode=mode)
        await client.start()
        try:
            async with asyncio.timeout(45):
                events = client.generate((1, 2, 3), max_new, SETTINGS)
                async for event in events:
                    if isinstance(event, protocol.Tokens):
                        break
                await client.sleep(drain_ms)
                done = [event async for event in events][-1]
                assert isinstance(done, protocol.Done)
                assert done.finish is finish
        finally:
            await client.close()

    asyncio.run(main())


def test_reshard_and_wake_report_the_committed_plan(monkeypatch: pytest.MonkeyPatch):
    a, b = "0000:01:00.0", "0000:02:00.0"
    monkeypatch.setenv("ENGINE_GPUS", f"{a},{b}")

    async def main() -> None:
        client = EngineClient([*ARGV, "--no-draft", "--no-vision"], mode=SleepMode.KEEP)
        try:
            await client.start()
            before = client.info["experts_planned"]
            replies: list[protocol.Placement] = []
            await client.reshard(protocol.Reshard((a,)), replies.append)
            assert replies[-1].phase == "committed", replies
            planned = str(replies[-1].data["experts_planned"])
            assert planned != before
            assert client.info["experts_planned"] == planned
            await client.sleep(0)
            assert (await client.wake())["experts_planned"] == planned
            assert client.state.starts == 1
        finally:
            await client.close()

    asyncio.run(main())


def test_replacement_child_keeps_the_last_committed_devices_and_caps(monkeypatch: pytest.MonkeyPatch):
    a, b = "0000:01:00.0", "0000:02:00.0"
    gib = 1 << 30
    monkeypatch.setenv("ENGINE_GPUS", f"{a},{b}")
    monkeypatch.setenv("ENGINE_GROUPS", "1,1")
    monkeypatch.setenv("ENGINE_GPU_LIMITS", f"{b}=21")

    async def main() -> None:
        client = EngineClient([*ARGV, "--no-draft", "--no-vision"], mode=SleepMode.EXIT)

        def active() -> list[tuple[str, int]]:
            return [(r["pci"], r["limit"]) for r in json.loads(client.info["placement"])]

        async def change(target: protocol.Reshard) -> str:
            reports: list[protocol.Placement] = []
            await client.reshard(target, reports.append)
            return reports[-1].phase

        try:
            await client.start()
            assert len(active()) == 2
            cap = 16 * gib + 123
            assert await change(protocol.Reshard((b,), (cap,))) == "committed"
            assert await change(protocol.Reshard((a,), (1,))) == "failed"
            await client.sleep(0)
            with monkeypatch.context() as missing:
                missing.delenv("ENGINE_GPUS")  # No PCI inventory for the mock child.
                with pytest.raises(EngineUnavailable, match="PCI inventory"):
                    await client.wake()
                assert client.asleep
            await client.wake()
            assert client.state.starts == 2
            assert active() == [(b, cap)]
            # The requested limit was temporary. The startup ceiling and group count are unchanged.
            assert await change(protocol.Reshard((b,))) == "committed"
            assert active() == [(b, 21 * gib)]
            await client.close()
            assert tokens(await run(client, (1, 2, 3), 4))
            assert active() == [(b, 21 * gib)]
            assert await change(protocol.Reshard((b, a))) == "committed"
            assert [pci for pci, _ in active()] == [b, a]
        finally:
            await client.close()

    asyncio.run(main())


def test_mode_exit_quits_the_child_and_a_wake_starts_another():
    async def main() -> None:
        client = EngineClient(ARGV, mode=SleepMode.EXIT)
        await client.start()
        before = await run(client, (4, 5, 6), 8)
        await client.sleep(0)
        assert (client.status, client.alive) == ("asleep", False)
        await client.wake()
        assert client.state.starts == 2
        assert tokens(await run(client, (4, 5, 6), 8)) == tokens(before)
        await client.close()

    asyncio.run(main())


# Like Nano, this core can close but cannot give back just the cards.
EXIT_ONLY = """
import sys
from engine import process
from engine.api.mock import MockEngine

class ExitOnly(MockEngine):
    def sleep(self):
        raise RuntimeError("native sleep unsupported")

process.make_engine = lambda *args: ExitOnly(realtime=True)
sys.exit(process.main())
"""


def test_exit_drains_and_cancels_without_native_sleep():
    async def main() -> None:
        client = EngineClient([sys.executable, "-c", EXIT_ONLY, *ARGV[3:]], mode=SleepMode.EXIT)
        await client.start()
        process = client._process  # pyright: ignore[reportPrivateUsage]
        assert process is not None
        events = client.generate((1, 2, 3), 3000, SETTINGS)
        async for event in events:
            if isinstance(event, protocol.Tokens):
                break
        ms = await client.sleep(50)
        done = [event async for event in events][-1]
        assert isinstance(done, protocol.Done)
        assert done.finish is protocol.Finish.CANCEL
        assert process.returncode == 0
        assert ms >= 50

    asyncio.run(main())


def test_exit_requires_a_clean_exit_even_after_asleep():
    async def main() -> None:
        child = "print('READY 4096 2', flush=True); input(); print('ASLEEP 1'); raise SystemExit(1)"
        client = EngineClient([sys.executable, "-c", child], mode=SleepMode.EXIT)
        await client.start()
        with pytest.raises(EngineUnavailable, match="exited"):
            await client.sleep(0)
        assert not client.alive

    asyncio.run(main())


def test_started_asleep_the_engine_loads_at_the_first_wake():
    async def main() -> None:
        client = EngineClient(ARGV, asleep=True)
        await client.start()
        assert (client.status, client.alive) == ("asleep", False)
        with pytest.raises(EngineUnavailable):
            await run(client, (1, 2, 3), 4)
        await client.wake()
        assert isinstance((await run(client, (1, 2, 3), 4))[-1], protocol.Done)
        await client.close()

    asyncio.run(main())
