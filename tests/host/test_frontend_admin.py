"""Sleep and wake from the front end (ADR-0032): the guards, the admin routes and the lease, with a
fake engine behind them."""

from __future__ import annotations

import asyncio
import socket
import sys
from collections.abc import Awaitable, Callable

import uvicorn
from starlette.applications import Starlette
from starlette.testclient import TestClient
from tokenizers import Tokenizer

from frontend import lease
from frontend.admin import Admin, Leases
from frontend.app import create_app
from frontend.engine_client import EngineClient, SleepMode
from frontend.model import Model
from tests.helpers import FakeEngine

CHAT = {"messages": [{"role": "user", "content": "hi"}]}


def test_asleep_health_is_503_and_no_request_reaches_the_engine(model: Model, tokenizer: Tokenizer):
    engine = FakeEngine(tokenizer, status="asleep")
    with TestClient(create_app(model, engine, Admin())) as client:
        health = client.get("/health")
        assert (health.status_code, health.json()["status"]) == (503, "asleep")
        for path, body in (("/v1/chat/completions", CHAT), ("/v1/messages", {**CHAT, "max_tokens": 8})):
            r = client.post(path, json={**body, "stream": True})
            assert r.status_code == 503, path
            assert "asleep" in r.json()["error"]["message"]
        assert engine.prompts == []
        r = client.post("/admin/wake")
        assert (r.status_code, r.json()["status"]) == (200, "ready")
        assert client.get("/health").status_code == 200
        assert client.post("/v1/chat/completions", json=CHAT).status_code == 200


def test_sleep_takes_the_drain_from_the_query_or_the_default(model: Model, tokenizer: Tokenizer):
    engine = FakeEngine(tokenizer)
    with TestClient(create_app(model, engine, Admin(drain_ms=5000))) as client:
        assert client.post("/admin/sleep?drain_ms=250").json() == {"status": "asleep", "ms": 1.5}
        assert client.post("/admin/sleep").status_code == 200
        assert client.post("/admin/sleep?drain_ms=soon").status_code == 400
        assert engine.sleeps == [250, 5000]


def test_a_failed_sleep_answers_503_without_a_duration(model: Model):
    child = "print('READY 4096 2', flush=True); input(); print('ERR - close failed'); raise SystemExit(1)"
    engine = EngineClient([sys.executable, "-c", child], mode=SleepMode.EXIT)
    with TestClient(create_app(model, engine, Admin())) as client:
        reply = client.post("/admin/sleep")
        assert reply.status_code == 503
        assert "close failed" in reply.json()["error"]
        assert "ms" not in reply.json()
        assert not engine.alive


def test_a_failed_wake_answers_503_and_stays_asleep(model: Model, tokenizer: Tokenizer):
    engine = FakeEngine(tokenizer, status="asleep", wake_error="the cards are taken")
    with TestClient(create_app(model, engine, Admin())) as client:
        r = client.post("/admin/wake")
        assert r.status_code == 503
        assert "the cards are taken" in r.json()["error"]
        assert client.post("/admin/lease").status_code == 503
        assert client.get("/health").status_code == 503


def test_cold_wake_timeout_is_unavailable(model: Model):
    engine = EngineClient([sys.executable, "-c", "input()"], start_timeout_s=0.1, asleep=True)
    with TestClient(create_app(model, engine, Admin())) as client:
        for route in ("wake", "lease"):
            reply = client.post(f"/admin/{route}")
            assert reply.status_code == 503
            assert "0.1 s" in reply.json()["error"]
            assert engine.asleep


def test_the_admin_routes_answer_on_the_admin_port_only(model: Model, tokenizer: Tokenizer):
    engine = FakeEngine(tokenizer)
    app = create_app(model, engine, Admin(port=8081))
    with TestClient(app, base_url="http://testserver:8080") as client:
        assert client.post("/admin/sleep").status_code == 404
    with TestClient(app, base_url="http://testserver:8081") as client:
        assert client.post("/admin/sleep").status_code == 200
    assert engine.sleeps == [30_000]
    with TestClient(create_app(model, FakeEngine(tokenizer))) as client:
        assert client.post("/admin/sleep").status_code == 404, "no Admin, no admin routes"


def serve(app: Starlette, body: Callable[[int], Awaitable[None]]) -> None:
    async def main() -> None:
        sock = socket.create_server(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            await asyncio.sleep(0.01)
        try:
            await body(port)
        finally:
            server.should_exit = True
            await task

    asyncio.run(main())


async def until(cond: Callable[[], bool], what: str) -> None:
    try:
        async with asyncio.timeout(10):
            while not cond():
                await asyncio.sleep(0.01)
    except TimeoutError as exc:
        raise AssertionError(what) from exc


def test_the_lease_wakes_the_engine_and_a_sleep_ends_it(model: Model, tokenizer: Tokenizer):
    """llama-swap's cmd (the lease) and cmdStop (lease --sleep), each run as llama-swap would."""
    engine = FakeEngine(tokenizer, status="asleep")

    async def body(port: int) -> None:
        url = f"http://127.0.0.1:{port}"
        held = asyncio.ensure_future(asyncio.to_thread(lease.main, [url]))
        await until(lambda: engine.status == "ready", "the lease wakes the engine")
        assert not held.done(), "the lease holds on"
        assert await asyncio.to_thread(lease.main, [url, "--sleep", "--drain-ms", "100"]) == 0
        assert await held == 0, "a sleep ends the lease, and the lease exits 0"
        assert engine.sleeps == [100]

    serve(create_app(model, engine, Admin(heartbeat_s=0.05)), body)


def test_a_dropped_lease_sleeps_the_engine(model: Model, tokenizer: Tokenizer):
    """Fail closed: the lease's connection ends without a sleep, and the front end sleeps on its own."""
    engine = FakeEngine(tokenizer, status="asleep")

    async def body(port: int) -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"POST /admin/lease HTTP/1.1\r\nhost: x\r\ncontent-length: 0\r\n\r\n")
        await writer.drain()
        head = b""
        while b'"ready"' not in head:
            head += await reader.read(4096)
        assert engine.status == "ready"
        writer.close()
        await until(lambda: engine.sleeps == [7000], "the engine sleeps once the last lease is gone")

    serve(create_app(model, engine, Admin(drain_ms=7000, heartbeat_s=0.05)), body)


def test_the_engine_sleeps_only_when_the_last_lease_is_gone(model: Model, tokenizer: Tokenizer):
    engine = FakeEngine(tokenizer, status="asleep")

    async def open_lease(port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"POST /admin/lease HTTP/1.1\r\nhost: x\r\ncontent-length: 0\r\n\r\n")
        head = b""
        while b'"ready"' not in head:
            head += await reader.read(4096)
        return reader, writer

    async def body(port: int) -> None:
        _, first = await open_lease(port)
        _, second = await open_lease(port)
        first.close()
        await asyncio.sleep(0.3)
        assert engine.sleeps == [], "one lease is still held"
        second.close()
        await until(lambda: len(engine.sleeps) == 1, "the last lease gone, the engine sleeps")

    serve(create_app(model, engine, Admin(heartbeat_s=0.05)), body)


class _PausedSleep(FakeEngine):
    def __init__(self, tokenizer: Tokenizer) -> None:
        super().__init__(tokenizer)
        self.sleep_started = asyncio.Event()
        self.finish_sleep = asyncio.Event()

    async def sleep(self, drain_ms: int) -> float:
        if drain_ms == 100:
            self.sleep_started.set()
            await self.finish_sleep.wait()
        return await super().sleep(drain_ms)


def test_a_lease_queued_during_sleep_owns_the_next_wake(tokenizer: Tokenizer):
    async def main() -> None:
        engine = _PausedSleep(tokenizer)
        leases = Leases(engine, Admin(drain_ms=7000))
        old, _ = await leases.take()
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            sleep = tasks.create_task(leases.sleep(100))
            await engine.sleep_started.wait()
            pending = tasks.create_task(leases.take())
            await asyncio.sleep(0)  # the new lease is queued behind sleep
            engine.finish_sleep.set()
            await sleep
            new, _ = await pending
            assert old.is_set()
            assert not new.is_set()
            assert not engine.asleep
            leases.release(new)
            await asyncio.sleep(0)
            assert engine.sleeps == [100, 7000]
            assert engine.asleep
            # The old response has not finished yet and cannot mask the lapse.
            leases.release(old)

    asyncio.run(main())


def test_an_explicit_sleep_supersedes_a_lapse_from_an_old_lease(tokenizer: Tokenizer):
    async def main() -> None:
        engine = _PausedSleep(tokenizer)
        leases = Leases(engine, Admin())
        ended, _ = await leases.take()
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            sleep = tasks.create_task(leases.sleep(100))
            await engine.sleep_started.wait()
            wake = tasks.create_task(leases.wake())
            await asyncio.sleep(0)  # the manual wake is queued behind sleep
            leases.release(ended)
            await asyncio.sleep(0)  # any lapse is now queued behind wake
            engine.finish_sleep.set()
            await sleep
            await wake
            await asyncio.sleep(0)  # any queued lapse has run
            assert engine.sleeps == [100]
            assert not engine.asleep

    asyncio.run(main())
