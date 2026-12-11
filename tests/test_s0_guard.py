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
    "configured_mode": "codex_only",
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


@pytest.mark.parametrize("body", [None, [], "x", {"codex": None}, {"codex": {}}, {}])
def test_unexpected_status_body_is_a_sign(body: Any) -> None:
    signs = production_signs(body)
    assert signs
    assert all(sign.startswith("status_unexpected:") for sign in signs)


def _without(key: str) -> dict[str, Any]:
    status = _status()
    if key.startswith("codex."):
        del status["codex"][key.removeprefix("codex.")]
    else:
        del status[key]
    return status


def _with(key: str, value: Any) -> dict[str, Any]:
    status = _status()
    if key.startswith("codex."):
        status["codex"][key.removeprefix("codex.")] = value
    else:
        status[key] = value
    return status


_FIELDS = [
    "mode",
    "configured_mode",
    "fallback_since",
    "refused_since",
    "codex",
    "codex.codex_disabled_reason",
    "codex.quota_hold_until",
    "codex.inflight_runs",
]

_MISTYPED = [
    ("mode", "CODEX"),
    ("mode", None),
    ("configured_mode", "fallback"),
    ("configured_mode", None),
    ("fallback_since", 0),
    ("refused_since", None),
    ("refused_since", "0"),
    ("refused_since", False),
    ("refused_since", -1),
    ("codex", None),
    ("codex", []),
    ("codex.codex_disabled_reason", 1),
    ("codex.quota_hold_until", False),
    ("codex.inflight_runs", None),
    ("codex.inflight_runs", 1.5),
]


@pytest.mark.parametrize("key", _FIELDS)
def test_missing_or_mistyped_field_is_a_sign(key: str) -> None:
    """PR #140 gate round 1 objection 1: no field of the expected shape may be absent."""
    signs = production_signs(_without(key))
    assert f"status_unexpected:{key}:missing" in signs


@pytest.mark.parametrize(("key", "value"), _MISTYPED)
def test_mistyped_field_is_a_sign(key: str, value: Any) -> None:
    signs = production_signs(_with(key, value))
    assert f"status_unexpected:{key}:mistyped" in signs


@pytest.mark.parametrize("mode", ["fallback", "shadow"])
def test_mode_other_than_codex_is_a_sign(mode: str) -> None:
    assert f"naysayer_{mode}" in production_signs(_status(mode=mode))


async def test_schema_violation_refuses_launch(tmp_path: Path) -> None:
    production = Production()
    production.status = {"codex": {}}
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted) as info:
        await S0GuardedBackend(codex, guard).chat_completions({})
    assert "status_unexpected:" in info.value.reason
    assert codex.launches == 0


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


class PausableStream:
    """A stream whose producer would keep going after each chunk."""

    def __init__(self) -> None:
        self.closed = False
        self.cancelled = 0
        self.produced = 0

    async def chat_completions_stream(self, request: dict[str, Any]) -> Any:
        try:
            while True:
                self.produced += 1
                yield b"chunk%d" % self.produced
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    self.cancelled += 1
                    raise
        finally:
            self.closed = True


async def test_trip_between_chunks_cancels_and_closes_stream(tmp_path: Path) -> None:
    """PR #140 gate round 1 objection 2: a trip while the consumer holds a
    chunk (and has not asked for the next) still stops and closes the stream."""
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")
    inner = PausableStream()
    stream = S0GuardedBackend(inner, guard).chat_completions_stream({})
    assert await stream.__anext__() == b"chunk1"
    # The consumer is paused here; the producer task is still registered.
    assert len(guard._running) == 1
    guard.trip("naysayer_502_refused")
    for _ in range(5):
        await asyncio.sleep(0)
    assert inner.closed
    produced_at_trip = inner.produced
    with pytest.raises(S0MeasurementHalted):
        while True:
            await stream.__anext__()
    assert inner.produced <= produced_at_trip + 1
    assert guard._running == set()


async def test_stream_completes_when_healthy(tmp_path: Path) -> None:
    guard = ProductionGuard(Production(), halt_file=tmp_path / "halt.json")

    class Finite:
        async def chat_completions_stream(self, request: dict[str, Any]) -> Any:
            for part in (b"a", b"b", b"c"):
                yield part

    chunks = [c async for c in S0GuardedBackend(Finite(), guard).chat_completions_stream({})]
    assert chunks == [b"a", b"b", b"c"]
    assert guard._running == set()


async def test_stream_error_propagates(tmp_path: Path) -> None:
    guard = ProductionGuard(Production(), halt_file=tmp_path / "halt.json")

    class Failing:
        async def chat_completions_stream(self, request: dict[str, Any]) -> Any:
            yield b"a"
            raise RuntimeError("boom")

    stream = S0GuardedBackend(Failing(), guard).chat_completions_stream({})
    assert await stream.__anext__() == b"a"
    with pytest.raises(RuntimeError, match="boom"):
        await stream.__anext__()
    assert not guard.tripped


async def test_consumer_closing_stream_closes_inner(tmp_path: Path) -> None:
    guard = ProductionGuard(Production(), halt_file=tmp_path / "halt.json")
    inner = PausableStream()
    stream = S0GuardedBackend(inner, guard).chat_completions_stream({})
    await stream.__anext__()
    await stream.aclose()
    assert inner.closed
    assert guard._running == set()
    assert not guard.tripped


# ---- durable state (PR #140 gate round 1 objection 3) --------------------


async def test_unwritable_halt_file_still_halts_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The halt file cannot be written: the session file written before the
    launch is left behind, so a restart with production healthy is halted."""
    import lexora.s0.guard as guard_module

    halt = tmp_path / "halt.json"
    first = ProductionGuard(Production(), halt_file=halt)

    async def quick() -> str:
        return "answer"

    await first.run_guarded(quick)
    real_write = guard_module._write_durably

    def failing_write(path: Path, text: str) -> None:
        if path == halt:
            raise OSError("disk full")
        real_write(path, text)

    monkeypatch.setattr(guard_module, "_write_durably", failing_write)
    first.trip("naysayer_502_refused")
    await first.stop()
    assert not halt.exists()
    monkeypatch.setattr(guard_module, "_write_durably", real_write)

    second = ProductionGuard(Production(), halt_file=halt)
    assert second.reason == "uncleared_session"
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted):
        await S0GuardedBackend(codex, second).chat_completions({})
    assert codex.launches == 0


async def test_uncleared_session_halts_restart(tmp_path: Path) -> None:
    """A process that ended without a clean stop (crash, kill) halts the next start."""
    halt = tmp_path / "halt.json"
    first = ProductionGuard(Production(), halt_file=halt)

    async def quick() -> str:
        return "answer"

    await first.run_guarded(quick)
    assert first.session_file.exists()
    # No stop(): the process died.
    second = ProductionGuard(Production(), halt_file=halt)
    assert second.tripped
    assert second.reason == "uncleared_session"


async def test_unwritable_session_refuses_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lexora.s0.guard as guard_module

    def failing_write(path: Path, text: str) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(guard_module, "_write_durably", failing_write)
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json")
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted) as info:
        await S0GuardedBackend(codex, guard).chat_completions({})
    assert info.value.reason == "session_unwritable:OSError"
    assert codex.launches == 0


async def test_clean_stop_clears_session(tmp_path: Path) -> None:
    halt = tmp_path / "halt.json"
    first = ProductionGuard(Production(), halt_file=halt)

    async def quick() -> str:
        return "answer"

    await first.run_guarded(quick)
    await first.stop()
    assert not first.session_file.exists()
    second = ProductionGuard(Production(), halt_file=halt)
    assert not second.tripped
    assert await second.run_guarded(quick) == "answer"


async def test_tripped_guard_keeps_session_on_stop(tmp_path: Path) -> None:
    halt = tmp_path / "halt.json"
    guard = ProductionGuard(Production(), halt_file=halt)

    async def quick() -> str:
        return "answer"

    await guard.run_guarded(quick)
    guard.trip("quota_hold")
    await guard.stop()
    assert guard.session_file.exists()
    assert halt.exists()


# ---- PR #140 gate round 2 ------------------------------------------------


@pytest.mark.parametrize("mode", [[], {}, ["codex"], {"codex": 1}])
def test_container_mode_is_a_mistyped_sign(mode: Any) -> None:
    """Objection 1: an unhashable ``mode`` is a sign, not a ``TypeError``."""
    assert "status_unexpected:mode:mistyped" in production_signs(_status(mode=mode))


@pytest.mark.parametrize("mode", [[], {}])
async def test_container_mode_trips_poller_and_cancels_active_run(tmp_path: Path, mode: Any) -> None:
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json", poll_interval_s=0.01)
    codex = FakeCodex()
    backend = S0GuardedBackend(codex, guard)
    guard.start()
    try:
        call = asyncio.ensure_future(backend.chat_completions({"model": "s0-measure"}))
        await asyncio.wait_for(codex.started.wait(), 1)
        production.status = _status(mode=mode)
        with pytest.raises(S0MeasurementHalted) as info:
            await asyncio.wait_for(call, 2)
        assert "status_unexpected:mode:mistyped" in info.value.reason
        assert codex.cancelled == 1
        assert (tmp_path / "halt.json").exists()
    finally:
        await guard.stop()


async def test_status_judgement_error_trips_and_cancels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any exception while judging the body trips the guard; the poller never dies silently."""
    import lexora.s0.guard as guard_module

    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json", poll_interval_s=0.01)
    codex = FakeCodex()
    backend = S0GuardedBackend(codex, guard)
    guard.start()
    try:
        call = asyncio.ensure_future(backend.chat_completions({"model": "s0-measure"}))
        await asyncio.wait_for(codex.started.wait(), 1)

        def broken(status: Any) -> list[str]:
            raise TypeError("unforeseen shape")

        monkeypatch.setattr(guard_module, "production_signs", broken)
        with pytest.raises(S0MeasurementHalted) as info:
            await asyncio.wait_for(call, 2)
        assert info.value.reason == "status_unexpected:judgement_error:TypeError"
        assert codex.cancelled == 1
    finally:
        await guard.stop()


async def test_initial_poll_trip_with_unwritable_halt_file_halts_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Objection 2: production is in trouble at start-up, before any launch,
    and the halt file cannot be written. The session file written by
    ``start()`` before the first poll still halts the restart."""
    import lexora.s0.guard as guard_module

    halt = tmp_path / "halt.json"
    real_write = guard_module._write_durably

    def failing_write(path: Path, text: str) -> None:
        if path == halt:
            raise OSError("disk full")
        real_write(path, text)

    monkeypatch.setattr(guard_module, "_write_durably", failing_write)
    production = Production()
    production.status = _status(refused_since=3)
    first = ProductionGuard(production, halt_file=halt, poll_interval_s=0.01)
    first.start()
    for _ in range(100):
        if first.tripped:
            break
        await asyncio.sleep(0.01)
    assert first.tripped
    await first.stop()
    assert not halt.exists()
    assert first.session_file.exists()
    monkeypatch.setattr(guard_module, "_write_durably", real_write)

    second = ProductionGuard(Production(), halt_file=halt)  # production recovered
    assert second.reason == "uncleared_session"
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted):
        await S0GuardedBackend(codex, second).chat_completions({})
    assert codex.launches == 0


async def test_start_refused_when_session_unwritable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Objection 2: no session marker, no operation -- start() raises and never polls."""
    import lexora.s0.guard as guard_module
    from lexora.s0.guard import S0GuardStartRefused

    def failing_write(path: Path, text: str) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(guard_module, "_write_durably", failing_write)
    production = Production()
    guard = ProductionGuard(production, halt_file=tmp_path / "halt.json", poll_interval_s=0.01)
    with pytest.raises(S0GuardStartRefused):
        guard.start()
    assert guard.tripped
    assert guard._loop_task is None
    assert production.calls == 0
    codex = FakeCodex()
    with pytest.raises(S0MeasurementHalted):
        await S0GuardedBackend(codex, guard).chat_completions({})
    assert codex.launches == 0


async def test_start_of_already_halted_guard_does_not_poll(tmp_path: Path) -> None:
    halt = tmp_path / "halt.json"
    halt.write_text('{"reason": "quota_hold"}\n', encoding="utf-8")
    production = Production()
    guard = ProductionGuard(production, halt_file=halt, poll_interval_s=0.01)
    guard.start()  # already durably halted: no raise, no poll
    assert guard._loop_task is None
    await guard.stop()
    assert production.calls == 0
