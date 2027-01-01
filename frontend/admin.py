"""The admin routes (ADR-0032): wake, sleep, and the lease that llama-swap's command holds.

They answer on the admin port only, which the front end binds apart from the API's, so a client of the API cannot
put the engine to sleep.

| Endpoint | What |
| --- | --- |
| `POST /admin/wake` | loads the engine; answers with its INFO once it is READY, or 503 with why not |
| `POST /admin/sleep[?drain_ms=n]` | drains, gives the cards back, ends every lease; answers with the engine's ms |
| `GET /admin/gpus` | current placement and most recent transition |
| `POST /admin/gpus` | accept an ordered target, without acknowledging release |
| `POST /admin/lease` | wakes the engine, then holds the response open, one line every few seconds |

A lease fails closed: once the last lease's connection ends, for whatever reason, the front end sleeps on its own,
so the engine cannot stay on the cards after llama-swap believes it gone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

import protocol
from frontend.engine_client import EngineUnavailable

log = logging.getLogger("frontend.admin")

type Handler = Callable[[Request], Coroutine[Any, Any, Response]]


class SleepingEngine(Protocol):
    @property
    def asleep(self) -> bool: ...

    async def wake(self) -> dict[str, str]: ...

    async def sleep(self, drain_ms: int) -> float: ...


@runtime_checkable
class PlacementEngine(SleepingEngine, Protocol):
    @property
    def info(self) -> dict[str, str]: ...

    @property
    def status(self) -> str: ...

    async def reshard(self, target: protocol.Reshard, report: Callable[[protocol.Placement], None]) -> None: ...


def _target(data: object) -> protocol.Reshard:
    if not isinstance(data, dict) or set(cast(dict[str, object], data)) - {"devices", "limits"}:
        raise ValueError("expected an object with devices and optional limits")
    fields = cast(dict[str, object], data)
    devices = fields.get("devices")
    limits = fields.get("limits", {})
    if not isinstance(devices, list) or not isinstance(limits, dict):
        raise ValueError("expected a device list and a map of byte limits")
    if any(not isinstance(d, str) for d in cast(list[object], devices)):
        raise ValueError("expected a list of PCI addresses")
    ids = tuple(cast(list[str], devices))
    caps = cast(dict[str, int], limits)
    target = protocol.Reshard(ids, tuple(caps.get(d, 0) for d in ids))
    if set(caps) - set(ids) or any(v == 0 for v in caps.values()):
        raise ValueError("limits must name requested GPUs and be positive")
    return target


@dataclass(frozen=True, slots=True)
class Admin:
    drain_ms: int = 30_000
    """How long a sleep lets the running requests go on before it cancels them."""
    port: int | None = None
    """The admin port: the routes answer there only. None: on every port, for the tests."""
    heartbeat_s: float = 10.0


class _Held(StreamingResponse):
    """A lease's response, which lets go of its lease however it ends, even before its first line."""

    def __init__(self, content: AsyncIterator[str], release: Callable[[], None]) -> None:
        super().__init__(content, media_type="application/x-ndjson")
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


class Leases:
    """The leases held, and the one order of wakes and sleeps."""

    def __init__(self, engine: SleepingEngine, admin: Admin) -> None:
        self._engine = engine
        self._admin = admin
        self._held: set[asyncio.Event] = set()
        """One per lease; set when a sleep ends it."""
        # Reserve the permit for the next waiter on release. Lock.locked() goes false
        # during that handoff and would let begin() overwrite the previous result.
        self._lock = asyncio.BoundedSemaphore(1)
        self._lapses: set[asyncio.Task[None]] = set()
        self._change: dict[str, object] = {}
        self._transition: asyncio.Task[None] | None = None

    def placement(self) -> dict[str, object]:
        """Only committed changes name released devices. Never report a stale result for a new process."""
        engine = self._engine
        if not isinstance(engine, PlacementEngine) or engine.status != "ready":
            return {"phase": "unavailable", "current": [], "released": []}
        info = engine.info
        if self._change.get("pid") == info.get("pid") and self._change:
            return self._change
        return {
            "phase": "idle",
            "visible": json.loads(info.get("visible_gpus", "[]")),
            "current": json.loads(info.get("placement", "[]")),
            "released": [],
        }

    async def begin(self, target: protocol.Reshard) -> Response:
        """Reserve the control lock before returning 202. Client disconnects do not cancel the drain."""
        if self._lock.locked():
            return JSONResponse({"error": "a control operation is in progress"}, status_code=409)
        engine = self._engine
        if not isinstance(engine, PlacementEngine) or engine.status != "ready" or not engine.info.get("placement"):
            raise EngineUnavailable("GPU control needs a running engine with PCI identifiers")
        before = json.loads(engine.info["placement"])
        self._change = {
            "id": uuid.uuid4().hex,
            "pid": engine.info.get("pid"),
            "phase": "planning",
            "requested": target.devices,
            "limits": {d: n for d, n in zip(target.devices, target.limits, strict=False) if n},
            "visible": json.loads(engine.info.get("visible_gpus", "[]")),
            "current": before,
            "released": [],
        }
        started = time.monotonic()

        def report(event: protocol.Placement) -> None:
            self._change.update(event.data, phase=event.phase)
            if event.phase == "committed":
                removed = [d["pci"] for d in before if d["pci"] not in target.devices]
                if event.data.get("release_confirmed") is True:
                    self._change["released"] = removed
                elif removed or event.data.get("release_confirmed") is False:
                    self._change["error"] = "new layout active, old release unconfirmed; do not reuse cards"

        async def run() -> None:
            try:
                await engine.reshard(target, report)
            except (EngineUnavailable, ConnectionError) as exc:
                self._change.update(phase="failed", error=str(exc), released=[])
            except Exception:
                log.exception("GPU control failed")
            finally:
                if self._change["phase"] in ("planning", "draining"):
                    self._change.update(phase="failed", error="no final placement reply", released=[])
                self._change["elapsed_ms"] = round(1000 * (time.monotonic() - started), 2)
                self._lock.release()

        await self._lock.acquire()
        self._transition = asyncio.create_task(run(), name="gpu-reshard")
        return JSONResponse(self._change, status_code=202, headers={"Location": "/admin/gpus"})

    @property
    def count(self) -> int:
        return len(self._held)

    async def wake(self) -> dict[str, str]:
        async with self._lock:
            return await self._engine.wake()

    async def sleep(self, drain_ms: int) -> float:
        async with self._lock:
            try:
                return await self._engine.sleep(drain_ms)
            finally:
                # A lapse queued during this sleep must not undo a later wake.
                held, self._held = self._held, set()
                for ended in held:
                    ended.set()

    async def take(self) -> tuple[asyncio.Event, dict[str, str]]:
        """Wake for a new lease. Return its end event and engine info; the caller releases the lease."""
        async with self._lock:
            ended = asyncio.Event()
            self._held.add(ended)
            try:
                return ended, await self._engine.wake()
            except BaseException:
                self.release(ended)
                raise

    def release(self, ended: asyncio.Event) -> None:
        if ended not in self._held:
            return
        self._held.remove(ended)
        if self._held:
            return
        task = asyncio.get_running_loop().create_task(self._lapse(self._held), name="lease-lapse")
        self._lapses.add(task)
        task.add_done_callback(self._lapses.discard)

    async def _lapse(self, held: set[asyncio.Event]) -> None:
        async with self._lock:
            if held is not self._held or held or self._engine.asleep:
                return
            log.warning("the last lease is gone: the engine sleeps")
            try:
                await self._engine.sleep(self._admin.drain_ms)
            except EngineUnavailable as exc:
                log.error("sleep after the last lease failed: %s", exc)

    async def lines(self, ended: asyncio.Event, info: dict[str, str]) -> AsyncIterator[str]:
        yield json.dumps({"status": "ready", "engine": info}) + "\n"
        while not ended.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ended.wait(), self._admin.heartbeat_s)
            if not ended.is_set():
                yield "\n"
        yield json.dumps({"status": "asleep"}) + "\n"


def routes(engine: SleepingEngine, admin: Admin) -> tuple[list[Route], Leases]:
    leases = Leases(engine, admin)

    def admin_only(handler: Handler) -> Handler:
        async def wrapped(request: Request) -> Response:
            server = request.scope.get("server") or (None, None)
            if admin.port is not None and server[1] != admin.port:
                return JSONResponse({"error": "not found"}, status_code=404)
            try:
                return await handler(request)
            except EngineUnavailable as exc:
                return JSONResponse({"status": "asleep", "error": str(exc)}, status_code=503)

        return wrapped

    async def wake(_: Request) -> Response:
        return JSONResponse({"status": "ready", "engine": await leases.wake()})

    async def sleep(request: Request) -> Response:
        drain_ms = admin.drain_ms
        if (value := request.query_params.get("drain_ms")) is not None:
            if not value.isdigit():
                return JSONResponse({"error": "drain_ms must be a whole number of milliseconds"}, status_code=400)
            drain_ms = int(value)
        ms = await leases.sleep(drain_ms)
        return JSONResponse({"status": "asleep", "ms": round(ms, 1)})

    async def gpus(request: Request) -> Response:
        if request.method != "POST":
            return JSONResponse(leases.placement(), headers={"Cache-Control": "no-store"})
        try:
            target = _target(await request.json())
        except (ValueError, RecursionError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return await leases.begin(target)

    async def lease(_: Request) -> Response:
        ended, info = await leases.take()
        return _Held(leases.lines(ended, info), lambda: leases.release(ended))

    return [
        Route("/admin/gpus", admin_only(gpus), methods=["GET", "POST"]),
        Route("/admin/wake", admin_only(wake), methods=["POST"]),
        Route("/admin/sleep", admin_only(sleep), methods=["POST"]),
        Route("/admin/lease", admin_only(lease), methods=["POST"]),
    ], leases
