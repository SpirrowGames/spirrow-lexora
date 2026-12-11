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
  - the status cannot be read (connection error, non-200, unexpected body).
    Production first: not knowing is treated as a sign.

* Once tripped it stays tripped for the life of the process, writes
  ``halt_file``, cancels every measurement run in flight and refuses every
  later launch. A process started while ``halt_file`` exists starts
  tripped. Resuming is a human decision in the thread (msg-1352 condition 2).

* :class:`S0GuardedBackend` wraps the measurement codex backend. Each call
  runs in its own task registered with the guard, so a trip cancels it; the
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
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from lexora.backends.base import BackendError
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

#: A probe returns the production status body, or raises.
Probe = Callable[[], Awaitable[dict[str, Any]]]


class S0MeasurementHalted(BackendError):
    """The production guard has tripped: no measurement run may start."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"S0 measurement halted by the production guard ({reason}); "
            "resuming is decided in T-naysayer-tool-roundtrip-s0"
        )


def production_signs(status: Any) -> list[str]:
    """The signs of production trouble in one ``/v1/naysayer/status`` body.

    An empty list means production looks healthy. A body that is not the
    expected shape is itself a sign (``status_unexpected``)."""
    if not isinstance(status, dict):
        return ["status_unexpected"]
    signs: list[str] = []
    if status.get("fallback_since") is not None:
        signs.append("naysayer_502_period")
    refused = status.get("refused_since")
    if isinstance(refused, int) and refused > 0:
        signs.append("naysayer_502_refused")
    if status.get("mode") == "unavailable":
        signs.append("naysayer_unavailable")
    codex = status.get("codex")
    if not isinstance(codex, dict):
        signs.append("status_unexpected")
        return signs
    reason = codex.get("codex_disabled_reason")
    if reason is not None:
        signs.append(f"codex_closed:{reason}")
    if codex.get("quota_hold_until") is not None:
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


class ProductionGuard:
    """Trips on a production sign; then cancels runs and refuses launches."""

    def __init__(self, probe: Probe, *, halt_file: str | Path, poll_interval_s: float = 5.0) -> None:
        self._probe = probe
        self.halt_file = Path(halt_file)
        self.poll_interval_s = poll_interval_s
        self._running: set[asyncio.Task[Any]] = set()
        self._loop_task: asyncio.Task[None] | None = None
        self.reason: str | None = None
        if self.halt_file.exists():
            try:
                previous = self.halt_file.read_text(encoding="utf-8").strip()
            except OSError:
                previous = ""
            self.reason = f"halt_file_present:{previous or 'unreadable'}"

    @property
    def tripped(self) -> bool:
        return self.reason is not None

    def trip(self, reason: str) -> None:
        """Trip once; later calls keep the first reason. Cancels every run in flight."""
        if self.reason is None:
            self.reason = reason
            logger.error("s0_guard_tripped", reason=reason, runs_cancelled=len(self._running))
            try:
                self.halt_file.parent.mkdir(parents=True, exist_ok=True)
                self.halt_file.write_text(json.dumps({"reason": reason}) + "\n", encoding="utf-8")
            except OSError as exc:
                # Still tripped in memory; the next start would not know.
                logger.error("s0_guard_halt_file_unwritable", path=str(self.halt_file), error=str(exc))
        for task in list(self._running):
            task.cancel()

    async def check(self) -> None:
        """Read production once; trip on a sign or on a failed read."""
        if self.tripped:
            return
        try:
            status = await self._probe()
        except Exception as exc:  # noqa: BLE001 - not knowing is a sign
            self.trip(f"production_unreadable:{type(exc).__name__}")
            return
        signs = production_signs(status)
        if signs:
            self.trip(",".join(signs))

    async def admit(self) -> None:
        """Raise :class:`S0MeasurementHalted` unless a run may start now."""
        await self.check()
        if self.reason is not None:
            raise S0MeasurementHalted(self.reason)

    async def run_guarded(self, call: Callable[[], Awaitable[Any]]) -> Any:
        """Admit, then run ``call`` in a task the guard can cancel."""
        await self.admit()
        task: asyncio.Task[Any] = asyncio.ensure_future(call())
        self._running.add(task)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled() and self.reason is not None:
                raise S0MeasurementHalted(self.reason) from None
            # Our caller was cancelled, not the run: pass it on to the run.
            task.cancel()
            raise
        finally:
            self._running.discard(task)

    def start(self) -> None:
        """Start polling (call from a running event loop)."""
        if self._loop_task is None:
            self._loop_task = asyncio.get_running_loop().create_task(self._poll())

    async def stop(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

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

    async def chat_completions_stream(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        async for chunk in self._guarded_stream(self._inner.chat_completions_stream(request, *args, **kwargs)):
            yield chunk

    async def completions_stream(self, request: dict[str, Any], *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        async for chunk in self._guarded_stream(self._inner.completions_stream(request, *args, **kwargs)):
            yield chunk

    async def _guarded_stream(self, stream: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        iterator = stream.__aiter__()
        while True:
            try:
                chunk = await self.guard.run_guarded(iterator.__anext__)
            except StopAsyncIteration:
                return
            yield chunk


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
