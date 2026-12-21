"""Keep a verification command and its descendants within the worker's lifetime on Linux."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from types import FrameType
from typing import IO

# Keep the worker lock held through orphan cleanup, even after a process-group kill.
worker_lock = ContextVar[int | None]("worker_lock", default=None)


def launch(
    command: Sequence[str | Path],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout: int | IO[bytes],
    stderr: int | IO[bytes],
    stdin: int | None = None,
) -> subprocess.Popen[bytes]:
    """Start a supervised command. Terminate its supervisor for an orderly stop, then wait for cleanup."""
    lock = worker_lock.get()
    return subprocess.Popen(
        [sys.executable, "-I", "-S", Path(__file__).resolve(), str(os.getpid()), *command],
        start_new_session=True,
        pass_fds=() if lock is None else (lock,),
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        stdin=stdin,
    )


def run(
    command: Sequence[str | Path],
    *,
    check: bool,
    cwd: Path,
    env: dict[str, str],
    input: bytes | None = None,
    timeout: float | None = None,
    stdout: int | IO[bytes] = subprocess.PIPE,
    stderr: int | IO[bytes] = subprocess.PIPE,
) -> subprocess.CompletedProcess[bytes]:
    """Like subprocess.run for binary commands. Stop the tree on timeout or interruption."""
    with launch(
        command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, stdin=subprocess.PIPE if input is not None else None
    ) as proc:
        try:
            out, err = proc.communicate(input, timeout=timeout)
        except BaseException:
            proc.terminate()
            raise
        result = subprocess.CompletedProcess(command, proc.wait(), out, err)
        if check:
            result.check_returncode()
        return result


def _reap() -> None:
    # A subreaper adopts even tests that CTest puts in separate process groups. Kill only
    # direct children: their PIDs cannot be reused until this single thread reaps them.
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return
        for pid in children.read_text().split():
            os.kill(int(pid), signal.SIGKILL)
        time.sleep(0.01)


def _main() -> int:
    parent = int(sys.argv[1])
    stopping = False

    def stop(_sig: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    # Parentage follows the whole process. Check both before and after starting the
    # command, including when the worker died before this interpreter even started.
    if os.getppid() != parent:
        return 1
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot adopt verification children")
    try:
        child = subprocess.Popen(sys.argv[2:])
        while child.poll() is None:
            lost = os.getppid() != parent
            if stopping or lost:
                child.terminate()
                try:
                    child.wait(timeout=3 if lost else 80)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
            time.sleep(0.03)
        return child.wait()
    finally:
        _reap()


if __name__ == "__main__":
    sys.exit(_main())
