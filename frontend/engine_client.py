"""The front end's side of the engine: the child process and the line protocol (DESIGN.md, section 1).

The front end starts the engine as its child and talks to it in token ids. Lines come back tagged with request ids
and are handed to each request's queue. If the engine dies, every request in flight gets an error, and the next
request starts it again, as Strata's server does (spec/STRATA_DECODE.md, section 10).

A request's images go before its GEN line: each image's patches in a memfd, named by an IMG line as
/proc/<pid>/fd/<n>, which the engine reads when it reads the line. The memfd is closed when the request ends.

The engine sleeps and wakes on request (ADR-0032). In mode `keep` the child stays and gives the cards
back (`SLEEP`), keeping the arena in host memory, and `WAKE` loads the cards again; in mode `exit` it quits after the
drain, and a wake starts it. While asleep, from the sleep's start until the wake's `READY`, no request starts it:
each is refused with EngineUnavailable.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import protocol
from frontend.images import PromptImage

log = logging.getLogger("frontend.engine")

LINE_LIMIT = 16 * 2**20
"""The longest line read: a 262K-token prompt is ~2 MB of ids as text."""


FAILED_EXIT_S = 10.0
"""How long a child that sent ERR - has to exit before it is killed. Its requests get their errors at its exit."""


class EngineUnavailable(RuntimeError):
    pass


class SleepMode(StrEnum):
    KEEP = "keep"
    """The child sleeps: the cards are freed, the arena and the child's runtime stay."""
    EXIT = "exit"
    """The child exits: the cards and the host memory go back, and a wake loads everything again."""


@dataclass(slots=True)
class EngineState:
    info: dict[str, str] = field(default_factory=lambda: {})
    max_context: int = 0
    slots: int = 0
    starts: int = 0
    running: dict[int, int] = field(default_factory=lambda: {})
    """Requests in flight: id to tokens generated so far."""


class EngineClient:
    def __init__(
        self,
        argv: Sequence[str],
        start_timeout_s: float = 600.0,
        mode: SleepMode = SleepMode.KEEP,
        asleep: bool = False,
    ) -> None:
        self.argv = list(argv)
        self.start_timeout_s = start_timeout_s
        self.mode = mode
        self.state = EngineState()
        self._asleep = asleep
        """From a sleep's start to a wake's READY: no request starts the engine."""
        self._waking = False
        self._sleeping = False
        self._placing = False
        self._committed: protocol.Reshard | None = None
        self._control: asyncio.Queue[protocol.Event] = asyncio.Queue()
        """The lines about the engine, not a request: INFO, READY, ASLEEP, PLACEMENT, and ERR - or the child's exit."""
        self._stats: asyncio.Queue[protocol.StatsReport] = asyncio.Queue()
        self._stats_lock = asyncio.Lock()
        """One STATS question at a time, so each answer is its own."""
        self._process: asyncio.subprocess.Process | None = None
        self._failed = False
        """ERR - ends service before the child has necessarily released the cards."""
        self._reader: asyncio.Task[None] | None = None
        self._queues: dict[int, asyncio.Queue[protocol.Event]] = {}
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._stopping: set[asyncio.Task[None]] = set()
        """Requests left early, draining; held here so the loop does not drop them."""

    @property
    def max_context(self) -> int:
        return self.state.max_context

    @property
    def info(self) -> dict[str, str]:
        return self.state.info

    @property
    def image_tokens_max(self) -> int:
        """The most tokens an image may have; 0 when the engine reads no images (or has not started)."""
        try:
            return int(self.state.info.get("image_tokens_max", "0"))
        except ValueError:
            return 0

    @property
    def slots(self) -> int:
        return self.state.slots

    @property
    def busy(self) -> int:
        return len(self.state.running)

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def asleep(self) -> bool:
        return self._asleep

    @property
    def status(self) -> str:
        """ready, stopped (restartable after exit), loading (a wake), sleeping (the drain), or asleep."""
        if self._waking:
            return "loading"
        if self._sleeping:
            return "sleeping"
        if self._asleep:
            return "asleep"
        return "ready" if self.alive and not self._failed else "stopped"

    def _check_child(self) -> None:
        if self._failed and self.alive:
            raise EngineUnavailable("the engine is exiting after a failure")

    async def start(self) -> None:
        # A placement owns the lifecycle lock, but its child is ready for GEN and STOP.
        if self._placing and self.alive and not self._failed:
            return
        async with self._lock:
            self._check_child()
            if self.alive or self._asleep:
                return
            await self._spawn()

    async def wake(self) -> dict[str, str]:
        """Loads the engine and returns its INFO, once it is READY. A child asleep is sent WAKE; with none, one is
        started. On failure the engine stays asleep, and a child that did not wake in time is killed."""
        async with self._lock:
            self._check_child()
            if self.alive and not self._asleep:
                return self.state.info
            self._waking = True
            try:
                if self.alive:
                    await self._wake_child()
                else:
                    await self._spawn()
            finally:
                self._waking = False
            self._asleep = False
            return self.state.info

    async def _wake_child(self) -> None:
        self._drain_control()
        info: dict[str, str] = {}
        try:
            async with asyncio.timeout(self.start_timeout_s):
                await self._send(protocol.Wake().encode())
                while True:
                    match await self._control.get():
                        case protocol.Info(facts=facts):
                            info.update(facts)
                        case protocol.Ready(max_context=ctx, slots=slots):
                            self.state.max_context, self.state.slots = ctx, slots
                            break
                        case protocol.Error(message=message):
                            raise EngineUnavailable(f"the engine failed to wake: {message}")
                        case _:
                            pass
        except asyncio.CancelledError:
            await self._kill()
            raise
        except ConnectionError as exc:
            await self._kill()
            raise EngineUnavailable(f"the engine failed to wake: {exc}") from exc
        except TimeoutError:
            await self._kill()
            raise EngineUnavailable(f"the engine did not wake within {self.start_timeout_s:g} s") from None
        self.state.info = info

    async def sleep(self, drain_ms: int) -> float:
        """Stops admitting, lets the running requests go on for up to drain_ms, cancels the rest, and gives the cards
        back. In exit mode the child closes the engine and exits. Returns the engine's elapsed milliseconds, or zero
        with no child. Raises EngineUnavailable on failure, killing a child that does not answer in time."""
        async with self._lock:
            self._asleep = True
            if not self.alive:
                return 0.0
            self._sleeping = True
            try:
                return await self._sleep_child(drain_ms)
            finally:
                self._sleeping = False

    async def reshard(self, target: protocol.Reshard, report: Callable[[protocol.Placement], None]) -> None:
        """Forward placement phases to report. On timeout or cancellation discard the child and its untagged reply."""
        async with self._lock:
            if not self.alive or self.asleep:
                raise EngineUnavailable("the engine is not awake")
            self._placing = True
            try:
                async with asyncio.timeout(self.start_timeout_s):
                    await self._place(target, report)
            except TimeoutError:
                await self._kill()
                raise EngineUnavailable(f"the engine did not reshard within {self.start_timeout_s:g} s") from None
            except asyncio.CancelledError, ConnectionError:
                await self._kill()
                raise
            finally:
                self._placing = False

    async def _place(self, target: protocol.Reshard, report: Callable[[protocol.Placement], None]) -> None:
        self._drain_control()
        await self._send(target.encode())
        while True:
            event = await self._control.get()
            if isinstance(event, protocol.Error):
                raise EngineUnavailable(event.message)
            if not isinstance(event, protocol.Placement):
                continue
            if event.phase == "committed":
                self._committed = target
                if "experts_planned" in event.data:
                    self.state.info["experts_planned"] = str(event.data["experts_planned"])
                layout = event.data["current"]
                self.state.info.update(
                    placement=json.dumps(layout, separators=(",", ":")),
                    cards=str(len(target.devices)),
                    pages=str(event.data["pages"]),
                    experts_cached=str(event.data["experts_cached"]),
                )
            report(event)
            if event.phase != "draining":
                return

    async def _sleep_child(self, drain_ms: int) -> float:
        self._drain_control()
        exit_after = self.mode is SleepMode.EXIT
        try:
            async with asyncio.timeout(drain_ms / 1e3 + 60):
                await self._send(protocol.Sleep(drain_ms, exit_after=exit_after).encode())
                while True:
                    match await self._control.get():
                        case protocol.Asleep(ms=ms):
                            if exit_after:
                                code = await self._wait_exit()
                                if code:
                                    raise EngineUnavailable(f"the engine exited ({code}) after sleep")
                            return ms
                        case protocol.Error(message=message):
                            await self._wait_exit()
                            raise EngineUnavailable(f"the engine failed to sleep: {message}")
                        case _:
                            pass
        except asyncio.CancelledError:
            await self._kill()
            raise
        except (TimeoutError, ConnectionError) as exc:
            await self._kill()
            raise EngineUnavailable(f"the engine did not sleep: {str(exc) or type(exc).__name__}") from exc

    async def _wait_exit(self) -> int:
        process = self._process
        assert process is not None
        assert self._reader is not None
        code = await process.wait()
        await asyncio.shield(self._reader)
        self._process = None
        self._reader = None
        return code

    def _drain_control(self) -> None:
        while not self._control.empty():
            self._control.get_nowait()

    async def _spawn(self) -> None:
        # The previous reader must finish failing its requests before any new queues exist.
        if self._process is not None:
            await self._wait_exit()
        log.info("starting the engine: %s", " ".join(self.argv))
        # A released card may now belong to another service. A child replacement,
        # including a wake in exit mode, must not revert to the original GPU list.
        env = {**os.environ, protocol.RESTART_GPUS: self._committed.encode()} if self._committed else None
        process = await asyncio.create_subprocess_exec(
            *self.argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=LINE_LIMIT, env=env
        )
        assert process.stdout is not None
        state = self.state
        state.info = {}
        try:
            async with asyncio.timeout(self.start_timeout_s):
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        raise EngineUnavailable(f"the engine exited while starting ({await process.wait()})")
                    event = protocol.parse_event(line.decode())
                    match event:
                        case protocol.Info(facts=facts):
                            state.info.update(facts)
                        case protocol.Ready(max_context=ctx, slots=slots):
                            state.max_context, state.slots = ctx, slots
                            break
                        case protocol.Error(message=message):
                            raise EngineUnavailable(f"the engine failed to start: {message}")
                        case _:
                            raise EngineUnavailable(f"unexpected line while starting: {line[:80]!r}")
        except BaseException as exc:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            if isinstance(exc, TimeoutError):
                raise EngineUnavailable(f"the engine did not start within {self.start_timeout_s:g} s") from None
            if isinstance(exc, (protocol.ProtocolError, UnicodeError)):
                raise EngineUnavailable(f"invalid engine startup reply: {exc}") from exc
            raise
        state.starts += 1
        self._failed = False
        self._process = process
        self._reader = asyncio.create_task(self._read(process), name="engine-reader")

    async def _read(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        try:
            while line := await process.stdout.readline():
                try:
                    event = protocol.parse_event(line.decode())
                except protocol.ProtocolError, UnicodeError:
                    log.exception("bad line from the engine")
                    continue
                # Tokens, progress and request errors do not need to inspect the control protocol.
                rid = getattr(event, "rid", None)
                if rid is not None:
                    if (q := self._queues.get(rid)) is not None:
                        q.put_nowait(event)
                    continue
                if isinstance(event, protocol.Error):
                    log.error("the engine failed: %s", event.message)
                    self._failed = True
                    self._control.put_nowait(event)
                    try:
                        async with asyncio.timeout(FAILED_EXIT_S):
                            await process.wait()
                    except TimeoutError:
                        log.error("the engine did not exit after it failed; killing it")
                        with contextlib.suppress(ProcessLookupError):
                            process.kill()
                    break
                if isinstance(event, protocol.StatsReport):
                    self._stats.put_nowait(event)
                else:
                    self._control.put_nowait(event)
        finally:
            code = await process.wait()
            log.log(logging.WARNING if code else logging.INFO, "the engine exited with %s", code)
            self._control.put_nowait(protocol.Error(None, f"the engine exited ({code})"))
            for rid, q in self._queues.items():
                q.put_nowait(protocol.Error(rid, f"the engine exited ({code})"))

    async def stats(self) -> dict[str, str]:
        """The engine's counters since it started (STATS): the core's and the scheduler's. Empty when no child runs,
        or none answers within 5 s. Never starts the engine."""
        if not self.alive:
            return {}
        async with self._stats_lock:
            while not self._stats.empty():
                self._stats.get_nowait()
            try:
                await self._send(protocol.Stats().encode())
                async with asyncio.timeout(5):
                    return (await self._stats.get()).counts
            except EngineUnavailable, ConnectionError, TimeoutError:
                return {}

    async def _send(self, line: str, *, gen: int | None = None) -> None:
        process = self._process
        async with self._write_lock:
            if gen is not None and self._asleep:
                raise EngineUnavailable("the engine is asleep")
            if process is None or process is not self._process or process.stdin is None or not self.alive:
                raise EngineUnavailable("the engine is not running")
            self._check_child()
            process.stdin.write(line.encode() + b"\n")
            # A cancelled drain still leaves GEN in the pipe. Before write, STOP would get no reply.
            if gen is not None:
                self._queues[gen] = asyncio.Queue()
            await process.stdin.drain()

    async def generate(
        self,
        prompt: Sequence[int],
        max_new: int,
        settings: protocol.Settings,
        images: Sequence[PromptImage] = (),
    ) -> AsyncGenerator[protocol.Event]:
        """The request's events, ending with Done or Error. Leaving early (a client gone, a stop string) sends
        STOP and drains the request's lines in the background, so they never reach a later request."""
        if self._asleep:
            raise EngineUnavailable("the engine is asleep")
        await self.start()
        rid = next(self._ids)
        self.state.running[rid] = 0
        finished = False
        fds: list[int] = []
        headers: list[str] = []
        try:
            for im in images:
                fd = os.memfd_create(f"image-{rid}", os.MFD_CLOEXEC)
                fds.append(fd)
                view = memoryview(im.pixels)
                while view:
                    view = view[os.write(fd, view) :]
                path = f"/proc/{os.getpid()}/fd/{fd}"
                headers.append(protocol.Img(rid, im.first, im.grid_h, im.grid_w, path, im.frames).encode())
            # Submit IMG and GEN together so cancellation cannot strand images in the child.
            await self._send(
                "\n".join([*headers, protocol.Gen(rid, max_new, tuple(prompt), settings).encode()]), gen=rid
            )
            q = self._queues[rid]
            while True:
                event = await q.get()
                if isinstance(event, protocol.Tokens):
                    self.state.running[rid] += len(event.ids)
                if isinstance(event, (protocol.Done, protocol.Error)):
                    finished = True
                yield event
                if finished:
                    return
        finally:
            self.state.running.pop(rid, None)
            if finished or rid not in self._queues:
                self._forget(rid, fds)
            else:
                task = asyncio.get_running_loop().create_task(self._stop(rid, fds))
                self._stopping.add(task)
                task.add_done_callback(self._stopping.discard)

    def _forget(self, rid: int, fds: list[int]) -> None:
        self._queues.pop(rid, None)
        for fd in fds:
            os.close(fd)

    async def _stop(self, rid: int, fds: list[int]) -> None:
        q = self._queues[rid]
        try:
            with contextlib.suppress(EngineUnavailable, ConnectionError):
                await self._send(protocol.Stop(rid).encode())
            async with asyncio.timeout(60):
                while not isinstance(await q.get(), (protocol.Done, protocol.Error)):
                    pass
        except TimeoutError:
            log.error("request %d did not finish after STOP", rid)
        finally:
            self._forget(rid, fds)

    async def close(self) -> None:
        if self._process is None:
            return
        if self._stopping:
            await asyncio.gather(*self._stopping)
        async with self._lock:
            await self._quit()

    async def _quit(self) -> None:
        if self._process is None:
            return
        with contextlib.suppress(EngineUnavailable, ConnectionError):
            await self._send(protocol.Quit().encode())
        try:
            async with asyncio.timeout(10):
                await self._wait_exit()
        except TimeoutError:
            await self._kill()

    async def _kill(self) -> None:
        process = self._process
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await self._wait_exit()
