"""The S0 measurement process's production guard (T-naysayer-tool-roundtrip-s0).

Human ruling of 2026-12-11 (on msg-1365 (A)): a production 502 / rate-limit
sign stops the running measurement and no later launch happens, without a
person watching. Signs are injected through the probe.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from lexora.s0.guard import (
    ProductionGuard,
    S0GuardedBackend,
    S0MeasurementHalted,
    install_guard,
    production_signs,
)

HEALTHY: dict[str, Any] = {
    "tier": "naysayer",
    "mode": "codex",
    "fallback_since": None,
    "refused_since": 0,
    "codex": {"codex_disabled_reason": None, "quota_hold_until": None, "inflight_runs": 1},
}


def _status(**changes: Any) -> dict[str, Any]:
    status = {**HEALTHY, "codex": dict(HEALTHY["codex"])}
    for key, value in changes.items():
        if key in ("codex_disabled_reason", "quota_hold_until"):
            status["codex"][key] = value
        else:
            status[key] = value
    return status


class Production:
    """A probe whose answer the test changes (the injected sign)."""

    def __init__(self) -> None:
        self.status: Any = HEALTHY
        self.error: Exception | None = None
        self.calls = 0

    async def __call__(self) -> dict[str, Any]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.status


class FakeCodex:
    """Stands in for the measurement CodexBackend: a run that keeps going."""

    def __init__(self) -> None:
        self.launches = 0
        self.cancelled = 0
        self.started = asyncio.Event()

    async def chat_completions(self, request: dict[str, Any]) -> dict[str, Any]:
        self.launches += 1
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return {"ok": True}

    async def chat_completions_stream(self, request: dict[str, Any]) -> Any:
        self.launches += 1
        yield b"first"
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        yield b"second"


# ---- the signs -----------------------------------------------------------


def test_healthy_production_has_no_sign() -> None:
    assert production_signs(HEALTHY) == []


@pytest.mark.parametrize(
    ("changes", "sign"),
    [
        ({"fallback_since": "2026-12-11T00:00:00+00:00"}, "naysayer_502_period"),
        ({"refused_since": 1}, "naysayer_502_refused"),
        ({"mode": "unavailable"}, "naysayer_unavailable"),
        ({"codex_disabled_reason": "quota_hold"}, "codex_closed:quota_hold"),
        ({"codex_disabled_reason": "tool_use_violation"}, "codex_closed:tool_use_violation"),
        ({"quota_hold_until": "2026-12-11T05:00:00+00:00"}, "quota_hold"),
    ],
)
def test_each_production_sign_is_recognised(changes: dict[str, Any], sign: str) -> None:
    assert sign in production_signs(_status(**changes))


@pytest.mark.parametrize("body", [None, [], "x", {"codex": None}])
def test_unexpected_status_body_is_a_sign(body: Any) -> None:
    assert "status_unexpected" in production_signs(body)


# ---- stop and no later launch -------------------------------------------


async def test_healthy_run_completes(tmp_path: Path) -> None:
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")

    async def quick() -> str:
        return "answer"

    assert await guard.run_guarded(quick) == "answer"
    assert not guard.tripped
    assert not (tmp_path / "halt.json").exists()


async def test_trip_cancels_running_run_and_refuses_later_launches(tmp_path: Path) -> None:
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json", poll_interval_s=0.01)
    codex = FakeCodex()
    backend = S0GuardedBackend(codex, guard)
    guard.start()
    try:
        call = asyncio.ensure_future(backend.chat_completions({"model": "s0-measure"}))
        await asyncio.wait_for(codex.started.wait(), 1)
        production.status = _status(codex_disabled_reason="quota_hold")  # inject the sign
        with pytest.raises(S0MeasurementHalted) as info:
            await asyncio.wait_for(call, 2)
        assert "codex_closed:quota_hold" in info.value.reason
        assert codex.cancelled == 1
        assert (tmp_path / "halt.json").exists()

        # Production recovers: still no launch (resuming is a human decision).
        production.status = HEALTHY
        with pytest.raises(S0MeasurementHalted):
            await backend.chat_completions({"model": "s0-measure"})
        assert codex.launches == 1
    finally:
        await guard.stop()


async def test_trip_stops_a_stream_mid_run(tmp_path: Path) -> None:
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json", poll_interval_s=0.01)
    codex = FakeCodex()
    backend = S0GuardedBackend(codex, guard)
    stream = backend.chat_completions_stream({"model": "s0-measure"})
    assert await stream.__anext__() == b"first"
    guard.start()
    try:
        nxt = asyncio.ensure_future(stream.__anext__())
        await asyncio.wait_for(codex.started.wait(), 1)
        production.status = _status(refused_since=2)
        with pytest.raises(S0MeasurementHalted):
            await asyncio.wait_for(nxt, 2)
        assert codex.cancelled == 1
    finally:
        await guard.stop()


async def test_no_launch_after_trip(tmp_path: Path) -> None:
    production = Production()
    production.status = _status(fallback_since="2026-12-11T00:00:00+00:00")
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")
    codex = FakeCodex()
    backend = S0GuardedBackend(codex, guard)
    with pytest.raises(S0MeasurementHalted):
        await backend.chat_completions({"model": "s0-measure"})
    assert codex.launches == 0


async def test_admit_reads_production_right_before_each_launch(tmp_path: Path) -> None:
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")

    async def quick() -> str:
        return "answer"

    await guard.run_guarded(quick)
    await guard.run_guarded(quick)
    assert production.calls == 2


async def test_unreadable_production_trips(tmp_path: Path) -> None:
    production = Production()
    production.error = ConnectionError("refused")
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted) as info:
        await S0GuardedBackend(codex, guard).chat_completions({})
    assert info.value.reason == "production_unreadable:ConnectionError"
    assert codex.launches == 0


async def test_halt_file_survives_restart(tmp_path: Path) -> None:
    halt = tmp_path / "halt.json"
    first = ProductionGuard(Production(), halt_file=halt)
    first.trip("codex_closed:quota_hold")
    # A new process (restart) with production healthy again.
    second = ProductionGuard(Production(), halt_file=halt)
    assert second.tripped
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted):
        await S0GuardedBackend(codex, second).chat_completions({})
    assert codex.launches == 0


async def test_caller_cancellation_is_not_a_halt(tmp_path: Path) -> None:
    guard = ProductionGuard(Production(), halt_file=tmp_path / "halt.json")
    codex = FakeCodex()
    call = asyncio.ensure_future(S0GuardedBackend(codex, guard).chat_completions({}))
    await asyncio.wait_for(codex.started.wait(), 1)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(0)
    assert codex.cancelled == 1
    assert not guard.tripped


def test_install_guard_wraps_only_codex_backends(tmp_path: Path) -> None:
    from lexora.backends.codex import CodexBackend

    codex = CodexBackend.__new__(CodexBackend)
    other = object()

    class Router:
        _backends: dict[str, Any] = {"s0-codex": codex, "other": other}

    guard = ProductionGuard(Production(), halt_file=tmp_path / "halt.json")
    assert install_guard(Router, guard) == ["s0-codex"]
    assert isinstance(Router._backends["s0-codex"], S0GuardedBackend)
    assert Router._backends["s0-codex"].inner is codex
    assert Router._backends["other"] is other
