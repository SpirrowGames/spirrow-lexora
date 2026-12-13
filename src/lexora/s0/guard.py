"""Production guard of the S0 measurement process (T-naysayer-tool-roundtrip-s0).

Human ruling of 2026-12-11 (on msg-1365 (A)): msg-1352 condition 2 ("stop
when production shows a 502 or a rate limit") is enforced by the
measurement process itself, not by a person watching. This module is that
mechanism:

* :class:`ProductionGuard` reads the production Lexora's
  ``GET /v1/naysayer/status`` (same host, loopback) every
  ``poll_interval_s`` and once more right before every launch. A sign of
  trouble trips it. Signs (:func:`production_signs`):

  - ``fallback_since`` set / ``refused_since`` > 0 / ``mode`` ==
    ``unavailable``: the codex_only wrapper has answered 502
    (``NaysayerCodexUnavailable``) since its last recovery;
  - ``codex.codex_disabled_reason`` set: codex is closed -- a quota hold
    (rate limit / usage limit), a latch, a failure hold, a slot hold;
  - ``codex.quota_hold_until`` set;
  - the status cannot be read (connection error, non-200), or its body is
    not the complete expected shape (a field missing or mistyped,
    ``configured_mode`` other than ``codex_only``), or ``mode`` is not
    ``codex``. Production first: not knowing is treated as a sign.

* Once tripped it stays tripped for the life of the process, writes
  ``halt_file``, cancels every measurement run in flight and refuses every
  later launch. A process started while ``halt_file`` exists starts
  tripped. A session file written before the first launch keeps a restart
  halted even when the halt file could not be written (see
  :class:`ProductionGuard`). Resuming is a human decision in the thread
  (msg-1352 condition 2).

* :class:`S0GuardedBackend` wraps the measurement codex backend. Each call
  -- a whole stream included, for its entire lifetime -- runs in its own
  task registered with the guard, so a trip cancels it; the
  codex backend's own cancellation path then kills and reaps ``codex exec``
  and latches ``aborted:cancelled`` in the measurement state DB.

It is not a time limit: nothing here reads how long a run has taken, so it
leaves check 3 (no fixed per-run limit) intact.

Pinned by ``tests/test_s0_guard.py`` (sign injection stops the running run:
``test_trip_cancels_running_run_and_refuses_later_launches``; no launch
after a trip: ``test_no_launch_after_trip`` and
``test_halt_file_survives_restart``; unreadable production trips:
``test_unreadable_production_trips``).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from lexora.backends.base import BackendError
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

#: A probe returns the production status body, or raises.
Probe = Callable[[], Awaitable[dict[str, Any]]]


class S0GuardStartRefused(RuntimeError):
    """The guard could not record its session durably; the process must not start."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"S0 production guard refused to start ({reason})")


class S0MeasurementHalted(BackendError):
    """The production guard has tripped: no measurement run may start."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"S0 measurement halted by the production guard ({reason}); "
            "resuming is decided in T-naysayer-tool-roundtrip-s0"
        )


#: ``mode`` values the production status may carry (``FallbackBackend.status_fields``).
_MODES = frozenset({"codex", "fallback", "unavailable", "shadow"})


def _schema_errors(status: dict[str, Any]) -> list[str]:
    """What is missing or mistyped in a ``/v1/naysayer/status`` body.

    The expected shape is the production naysayer tier behind the
    ``codex_only`` fallback wrapper (``config/lexora_config.yaml``): the
    endpoint then always carries every field below. Anything else -- a
    missing key, a wrong type, another ``configured_mode`` -- is not a
    shape this guard can judge, so it is a sign (fail closed, PR #140 gate
    round 1 objection 1). Pinned by
    ``tests/test_s0_guard.py::test_missing_or_mistyped_field_is_a_sign``.
    """
    errors: list[str] = []

    def need(container: dict[str, Any], key: str, check: Callable[[Any], bool], where: str) -> None:
        if key not in container:
            errors.append(f"{where}{key}:missing")
        elif not check(container[key]):
            errors.append(f"{where}{key}:mistyped")

    def opt_str(v: Any) -> bool:
        return v is None or isinstance(v, str)

    def count(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0

    # ``isinstance`` first: ``[] in frozenset`` raises ``TypeError`` (PR #140
    # gate round 2 objection 1).
    need(status, "mode", lambda v: isinstance(v, str) and v in _MODES, "")
    need(status, "configured_mode", lambda v: v == "codex_only", "")
    need(status, "fallback_since", opt_str, "")
    need(status, "refused_since", count, "")
    need(status, "codex", lambda v: isinstance(v, dict), "")
    codex = status.get("codex")
    if isinstance(codex, dict):
        need(codex, "codex_disabled_reason", opt_str, "codex.")
        need(codex, "quota_hold_until", opt_str, "codex.")
        need(codex, "inflight_runs", count, "codex.")
    return errors


def production_signs(status: Any) -> list[str]:
    """The signs of production trouble in one ``/v1/naysayer/status`` body.

    An empty list means production looks healthy: every field of the
    expected shape is present and well-typed, ``mode`` is ``codex`` and no
    trouble field is set. A body that is not that shape is itself a sign
    (``status_unexpected:<field>:<missing|mistyped>``), and no other field
    is interpreted then. Pinned by
    ``tests/test_s0_guard.py::test_missing_or_mistyped_field_is_a_sign`` and
    ``tests/test_s0_guard.py::test_each_production_sign_is_recognised``.
    """
    if not isinstance(status, dict):
        return ["status_unexpected:body"]
    errors = _schema_errors(status)
    if errors:
        return [f"status_unexpected:{e}" for e in errors]
    signs: list[str] = []
    if status["fallback_since"] is not None:
        signs.append("naysayer_502_period")
    if status["refused_since"] > 0:
        signs.append("naysayer_502_refused")
    if status["mode"] != "codex":
        signs.append(f"naysayer_{status['mode']}")
    codex = status["codex"]
    if codex["codex_disabled_reason"] is not None:
        signs.append(f"codex_closed:{codex['codex_disabled_reason']}")
    if codex["quota_hold_until"] is not None:
        signs.append("quota_hold")
    return signs


def http_probe(url: str, timeout_s: float) -> Probe:
    """A probe that GETs ``url`` and returns the JSON body; raises on any failure."""

    async def probe() -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.get(url)
        if response.status_code != 200:
            raise RuntimeError(f"status endpoint answered {response.status_code}")
        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeError("status endpoint body is not an object")
        return body

    return probe


def _write_durably(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` and fsync it; raise ``OSError`` on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


class ProductionGuard:
    """Trips on a production sign; then cancels runs and refuses launches.

    Durable state (PR #140 gate round 1 objection 3). Two files, both in
    the directory of ``halt_file``:

    * ``halt_file`` -- written on a trip. While it exists, every process
      starts tripped.
    * the session file (``<halt_file>.session``) -- written and fsynced
      by :meth:`start` before the first poll (and, for a guard used without
      :meth:`start`, before the first launch), removed only by a clean
      :meth:`stop` of a guard that never tripped. A process that finds it
      already present at start (the previous process tripped, crashed, or
      could not write the halt file) starts tripped, as
      ``uncleared_session``. So a trip whose halt-file write failed still
      leaves the session file behind, and the restart is halted.

    If the session file cannot be written, the guard trips, no run starts,
    and :meth:`start` raises :class:`S0GuardStartRefused`. Resuming after either file is left behind is the human decision
    in the thread: a person removes the file(s).

    Pinned by ``tests/test_s0_guard.py::test_unwritable_halt_file_still_halts_restart``,
    ``tests/test_s0_guard.py::test_uncleared_session_halts_restart``,
    ``tests/test_s0_guard.py::test_unwritable_session_refuses_launch`` and
    ``tests/test_s0_guard.py::test_clean_stop_clears_session`` and
    ``tests/test_s0_guard.py::test_initial_poll_trip_with_unwritable_halt_file_halts_restart``.
    """

    def __init__(self, probe: Probe, *, halt_file: str | Path, poll_interval_s: float = 5.0) -> None:
        self._probe = probe
        self.halt_file = Path(halt_file)
        self.session_file = self.halt_file.with_name(self.halt_file.name + ".session")
        self.poll_interval_s = poll_interval_s
        self._running: set[asyncio.Task[Any]] = set()
        self._loop_task: asyncio.Task[None] | None = None
        self._session_open = False
        self.reason: str | None = None
        self._started_tripped = False
        if self.halt_file.exists():
            try:
                previous = self.halt_file.read_text(encoding="utf-8").strip()
            except OSError:
                previous = ""
            self.reason = f"halt_file_present:{previous or 'unreadable'}"
        elif self.session_file.exists():
            self.reason = "uncleared_session"
        # A guard that starts tripped is already durably halted by the file
        # that tripped it; it needs no session of its own and never polls.
        self._started_tripped = self.reason is not None

    @property
    def tripped(self) -> bool:
        return self.reason is not None

    def trip(self, reason: str) -> None:
        """Trip once; later calls keep the first reason. Cancels every run in flight."""
        if self.reason is None:
            self.reason = reason
            logger.error("s0_guard_tripped", reason=reason, runs_cancelled=len(self._running))
            try:
                _write_durably(self.halt_file, json.dumps({"reason": reason}) + "\n")
            except OSError as exc:
                # The session file (written before polling starts and before
                # any launch, never removed after a trip) still halts the
                # next start.
                logger.error("s0_guard_halt_file_unwritable", path=str(self.halt_file), error=str(exc))
        for task in list(self._running):
            task.cancel()

    def _open_session(self) -> None:
        """Record the session durably before the first launch; trip if that fails."""
        if self._session_open or self.tripped:
            return
        try:
            _write_durably(self.session_file, json.dumps({"pid": os.getpid()}) + "\n")
        except OSError as exc:
            self.trip(f"session_unwritable:{type(exc).__name__}")
            return
        self._session_open = True

    async def check(self) -> None:
        """Read production once; trip on a sign or on a failed read."""
        if self.tripped:
            return
        try:
            status = await self._probe()
        except Exception as exc:  # noqa: BLE001 - not knowing is a sign
            self.trip(f"production_unreadable:{type(exc).__name__}")
            return
        try:
            signs = production_signs(status)
        except Exception as exc:  # noqa: BLE001 - a body we cannot judge is a sign
            # Fail closed for any shape the schema check did not foresee
            # (PR #140 gate round 2 objection 1); never let the poller die
            # without tripping. Pinned by
            # ``tests/test_s0_guard.py::test_status_judgement_error_trips_and_cancels``.
            self.trip(f"status_unexpected:judgement_error:{type(exc).__name__}")
            return
        if signs:
            self.trip(",".join(signs))

    async def admit(self) -> None:
        """Raise :class:`S0MeasurementHalted` unless a run may start now."""
        self._open_session()
        await self.check()
        if self.reason is not None:
            raise S0MeasurementHalted(self.reason)

    def register(self, task: asyncio.Task[Any]) -> None:
        """Make ``task`` cancellable by a trip until :meth:`unregister`."""
        self._running.add(task)
        if self.tripped:
            task.cancel()

    def unregister(self, task: asyncio.Task[Any]) -> None:
        self._running.discard(task)

    async def run_guarded(self, call: Callable[[], Awaitable[Any]]) -> Any:
        """Admit, then run ``call`` in a task the guard can cancel."""
        await self.admit()
        task: asyncio.Task[Any] = asyncio.ensure_future(call())
        self.register(task)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled() and self.reason is not None:
                raise S0MeasurementHalted(self.reason) from None
            # Our caller was cancelled, not the run: pass it on to the run.
            task.cancel()
            raise
        finally:
            self.unregister(task)

    def start(self) -> None:
        """Record the session durably, then start polling (call from a running loop).

        The session file is written before the first poll, so a trip found
        by that poll is durable even when the halt-file write fails (PR #140
        gate round 2 objection 2). If the session file cannot be written the
        guard trips and this raises :class:`S0GuardStartRefused`: the
        process does not start. Pinned by
        ``tests/test_s0_guard.py::test_initial_poll_trip_with_unwritable_halt_file_halts_restart``
        and ``tests/test_s0_guard.py::test_start_refused_when_session_unwritable``.
        """
        self._open_session()
        if not self._session_open and not self._started_tripped:
            raise S0GuardStartRefused(self.reason or "session_unwritable")
        if self._loop_task is None and not self.tripped:
            self._loop_task = asyncio.get_running_loop().create_task(self._poll())

    async def stop(self) -> None:
        """Stop polling. A guard that never tripped clears its session file."""
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        if self._session_open and not self.tripped:
            try:
                self.session_file.unlink()
            except OSError as exc:
                # Left behind: the next start is halted (fail closed).
                logger.error("s0_guard_session_not_cleared", path=str(self.session_file), error=str(exc))
            self._session_open = False

    async def _poll(self) -> None:
        while not self.tripped:
            await self.check()
            if self.tripped:
                return
            await asyncio.sleep(self.poll_interval_s)


class S0GuardedBackend:
    """The measurement codex backend behind :class:`ProductionGuard`.

    Same delegation pattern as ``lexora.ingress.gate.IngressBackend``."""

    def __init__(self, inner: Any, guard: ProductionGuard) -> None:
        self._inner = inner
        self.guard = guard

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def inner(self) -> Any:
        return self._inner

    async def chat_completions(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.guard.run_guarded(lambda: self._inner.chat_completions(request, *args, **kwargs))

    async def completions(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.guard.run_guarded(lambda: self._inner.completions(request, *args, **kwargs))

    # Plain ``def`` returning the guarded generator itself (not a wrapping
    # ``async for``), so the caller's ``aclose`` reaches ``_guarded_stream``'s
    # cleanup and from there the inner stream.
    def chat_completions_stream(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        return self._guarded_stream(lambda: self._inner.chat_completions_stream(request, *args, **kwargs))

    def completions_stream(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        return self._guarded_stream(lambda: self._inner.completions_stream(request, *args, **kwargs))

    async def _guarded_stream(self, open_stream: Callable[[], AsyncIterator[bytes]]) -> AsyncIterator[bytes]:
        """Run the whole stream in one producer task registered with the guard.

        The producer is registered for the stream's entire lifetime, so a
        trip cancels it also while the consumer holds a chunk and has not
        asked for the next one (PR #140 gate round 1 objection 2). The
        producer closes the inner iterator (``aclose``) on every exit, which
        runs the codex backend's own cleanup. Pinned by
        ``tests/test_s0_guard.py::test_trip_between_chunks_cancels_and_closes_stream``
        and ``tests/test_s0_guard.py::test_trip_stops_a_stream_mid_run``.
        """
        await self.guard.admit()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=1)
        iterator = open_stream().__aiter__()

        async def produce() -> None:
            try:
                async for chunk in iterator:
                    await queue.put(("chunk", chunk))
                await queue.put(("end", None))
            finally:
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    await aclose()

        producer: asyncio.Task[None] = asyncio.ensure_future(produce())
        self.guard.register(producer)
        try:
            while True:
                getter: asyncio.Task[tuple[str, Any]] = asyncio.ensure_future(queue.get())
                await asyncio.wait({getter, producer}, return_when=asyncio.FIRST_COMPLETED)
                if getter.done():
                    kind, value = getter.result()
                    if kind == "end":
                        return
                    yield value
                    continue
                getter.cancel()
                if producer.cancelled():
                    if self.guard.reason is not None:
                        raise S0MeasurementHalted(self.guard.reason)
                    raise asyncio.CancelledError
                exc = producer.exception()
                if exc is not None:
                    raise exc
                # The producer ended normally; what it queued is still ours.
                while not queue.empty():
                    kind, value = queue.get_nowait()
                    if kind == "end":
                        return
                    yield value
                return
        finally:
            self.guard.unregister(producer)
            if not producer.done():
                producer.cancel()
                try:
                    await producer
                except (asyncio.CancelledError, Exception):  # noqa: BLE001 - cleanup only
                    pass


def install_guard(backend_router: Any, guard: ProductionGuard) -> list[str]:
    """Wrap every codex backend of ``backend_router`` with ``guard``.

    Returns the wrapped backend names. Called by ``lexora.main`` only when
    the config carries ``s0_guard`` (the measurement config)."""
    from lexora.backends.codex import CodexBackend

    wrapped: list[str] = []
    backends: dict[str, Any] = backend_router._backends
    for name, backend in list(backends.items()):
        if isinstance(backend, CodexBackend):
            backends[name] = S0GuardedBackend(backend, guard)
            wrapped.append(name)
    return wrapped
