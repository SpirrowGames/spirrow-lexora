"""WORKER: the parse worker behind ``POST /v1/syntax/units`` (design v3.10 / v3.11 / v3.12).

Clause implemented (design v3.11 Obj-15-1, transcribed in T-syntax-units-api msg-1229)::

    Admission : at most 1 running + 4 queued per Lexora process.
                If the queue is full, the server returns 503 straight away.
    Deadline  : 30 s from when the request is received, waiting time included.
                If the deadline passes while the request is still queued, it is dropped from
                the queue and comes back `unparsed`.
    Timeout   : if the deadline passes while the request is running, the server sends
                SIGKILL to the worker, reaps it with waitpid, and starts a new worker. The
                timed-out request comes back `unparsed`. The next queued request starts on the
                new worker.
                Crashes and running out of memory go through the same reap-and-restart path.

and from design v3.10 Obj-14-1 (msg-1228): a single-worker pool, respawned if it dies, memory
capped with ``RLIMIT_AS`` (512 MiB). The Lexora process only hands the job over and reads the
result back; parsing never runs in it.

How each rule is pinned (``tests/syntax/test_worker.py``):

- a sixth request while 1 runs and 4 wait raises :class:`WorkerBusy` (the route's 503):
  ``test_full_queue_sixth_request_is_busy``;
- a request whose deadline passes while it waits comes back unparsed without running:
  ``test_deadline_counts_waiting_time``;
- a running request past its deadline is killed, the worker reaped and restarted, and the next
  request succeeds on the new worker: ``test_timeout_kills_reaps_and_restarts``;
- a worker that exits (``os._exit``) takes the same path: ``test_crash_restarts_worker``;
- a worker over its memory cap takes the same path (POSIX only, ``resource`` is POSIX):
  ``test_memory_cap_restarts_worker``;
- the event loop keeps serving other coroutines while a job hangs:
  ``test_event_loop_stays_responsive_during_hang``.

``Process.kill()`` sends SIGKILL on POSIX (TerminateProcess on Windows) and ``Process.join()``
is the ``waitpid`` reap.

The parse function is given by reference (a module-level callable, picklable under ``spawn``),
so this module carries no grammar and no unit-selection logic: those are ``units.py``'s.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any

MIB = 1024 * 1024
WORKER_MAX_RUNNING = 1
WORKER_MAX_QUEUED = 4
WORKER_DEADLINE_S = 30.0
WORKER_RLIMIT_AS_BYTES = 512 * MIB

ParseFn = Callable[[Any], Any]


class WorkerBusy(Exception):
    """Admission refused: 1 running + 4 queued already. The route answers 503."""


@dataclass(frozen=True)
class WorkerResult:
    """``ok`` with the parse function's return value, or not ``ok`` with the reason every file
    of the request comes back ``unparsed``."""

    ok: bool
    value: Any = None
    reason: str = ""


def _child_main(conn: Connection, parse_fn: ParseFn, rlimit_as: int | None) -> None:
    if rlimit_as is not None:
        try:
            import resource  # POSIX only

            resource.setrlimit(resource.RLIMIT_AS, (rlimit_as, rlimit_as))
        except (ImportError, ValueError, OSError):
            pass
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        try:
            value = parse_fn(job)
        except MemoryError:
            # Out of memory goes through reap-and-restart, not through an answer.
            os._exit(70)
        except Exception as exc:  # noqa: BLE001 - one job's failure is that job's `unparsed`
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
            continue
        conn.send(("ok", value))


class ParseWorkerPool:
    """One worker process, at most ``max_running`` + ``max_queued`` requests admitted."""

    def __init__(
        self,
        parse_fn: ParseFn,
        *,
        max_running: int = WORKER_MAX_RUNNING,
        max_queued: int = WORKER_MAX_QUEUED,
        deadline_s: float = WORKER_DEADLINE_S,
        rlimit_as: int | None = WORKER_RLIMIT_AS_BYTES,
    ) -> None:
        if max_running != 1:
            raise ValueError("the worker pool is a single worker (design v3.10)")
        self._parse_fn = parse_fn
        self._max_queued = max_queued
        self._deadline_s = deadline_s
        self._rlimit_as = rlimit_as
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._conn: Connection | None = None
        self._lock = asyncio.Lock()
        self._running = 0
        self._queued = 0
        self.restarts = 0

    # -- observation -------------------------------------------------------------------------
    @property
    def running(self) -> int:
        return self._running

    @property
    def queued(self) -> int:
        return self._queued

    @property
    def worker_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    # -- lifecycle ---------------------------------------------------------------------------
    def _spawn(self) -> None:
        parent, child = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_child_main,
            args=(child, self._parse_fn, self._rlimit_as),
            daemon=True,
            name="lexora-syntax-worker",
        )
        proc.start()
        child.close()
        self._proc, self._conn = proc, parent

    def _kill_and_reap(self) -> None:
        proc, conn = self._proc, self._conn
        self._proc, self._conn = None, None
        if conn is not None:
            conn.close()
        if proc is not None:
            if proc.is_alive():
                proc.kill()  # SIGKILL on POSIX
            proc.join()  # waitpid
            proc.close()

    def _restart(self) -> None:
        self._kill_and_reap()
        self._spawn()
        self.restarts += 1

    def start(self) -> None:
        if self._proc is None:
            self._spawn()

    def close(self) -> None:
        self._kill_and_reap()

    # -- requests ----------------------------------------------------------------------------
    async def submit(self, job: Any, *, received_at: float | None = None) -> WorkerResult:
        """Run ``job`` on the worker. ``received_at`` is ``time.monotonic()`` when the HTTP
        request arrived; the deadline counts from there, waiting time included.

        Raises :class:`WorkerBusy` when the queue is full; every other failure is a
        :class:`WorkerResult` with ``ok=False``."""
        start = time.monotonic() if received_at is None else received_at
        deadline = start + self._deadline_s
        if self._running + self._queued >= 1 + self._max_queued:
            raise WorkerBusy(f"running={self._running} queued={self._queued}")
        self._queued += 1
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return WorkerResult(False, reason="deadline passed while queued")
            try:
                await asyncio.wait_for(self._lock.acquire(), timeout=remaining)
            except asyncio.TimeoutError:
                return WorkerResult(False, reason="deadline passed while queued")
        finally:
            self._queued -= 1
        self._running += 1
        try:
            return await self._run(job, deadline)
        finally:
            self._running -= 1
            self._lock.release()

    async def _run(self, job: Any, deadline: float) -> WorkerResult:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return WorkerResult(False, reason="deadline passed while queued")
        if self._proc is None or not self._proc.is_alive():
            if self._proc is not None:
                self._restart()
            else:
                self._spawn()
        conn = self._conn
        assert conn is not None
        loop = asyncio.get_running_loop()
        try:
            conn.send(job)
            ready = await loop.run_in_executor(None, conn.poll, max(remaining, 0.0))
            if not ready:
                self._restart()
                return WorkerResult(False, reason="deadline passed while running; worker killed")
            kind, value = conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            self._restart()
            return WorkerResult(False, reason="worker died; restarted")
        except asyncio.CancelledError:
            # The caller went away mid-job: the worker may still be computing, and its late
            # answer must not be read as the next job's. Restart it before the lock is released.
            self._restart()
            raise
        if kind == "ok":
            return WorkerResult(True, value=value)
        return WorkerResult(False, reason=str(value))
