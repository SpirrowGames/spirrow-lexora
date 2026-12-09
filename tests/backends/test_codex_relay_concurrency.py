"""S0 stage 1, check 5 (fault injection, fake CLI): while one long review
holds the only codex slot, every other request ends either in a real answer
or an explicit failure -- never silently. Notifier / PR-gate delivery is
outside this backend (fallback wrapper and MindWire) and is not pinned here.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest

from lexora.backends.codex import (
    CodexNotVerifiedError,
    CodexSlotTimeout,
    CodexStalled,
    CodexUnverifiableRun,
)
from tests.backends.test_codex_relay_backend import first_request, make


async def _started(backend, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not backend._semaphore.locked():
        assert loop.time() < end, "holder never took the slot"
        await asyncio.sleep(0.02)


async def test_waiter_without_limit_gets_a_real_answer(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_slow", progress_silence_s=1.0)
    holder = asyncio.create_task(backend.chat_completions(first_request()))
    await _started(backend)
    waiter = asyncio.create_task(backend.chat_completions(first_request()))
    a, b = await asyncio.gather(holder, waiter)
    assert a["choices"][0]["finish_reason"] == b["choices"][0]["finish_reason"] == "stop"


async def test_waiter_with_slot_limit_fails_explicitly(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_slow", progress_silence_s=1.0)
    holder = asyncio.create_task(backend.chat_completions(first_request()))
    await _started(backend)
    with pytest.raises(CodexSlotTimeout):
        await backend.chat_completions(first_request(), slot_wait_s=0.2)
    assert (await holder)["choices"][0]["finish_reason"] == "stop"


async def test_cancel_while_waiting_leaves_holder_and_gate_intact(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_slow", progress_silence_s=1.0)
    holder = asyncio.create_task(backend.chat_completions(first_request()))
    await _started(backend)
    waiter = asyncio.create_task(backend.chat_completions(first_request()))
    await asyncio.sleep(0.2)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert (await holder)["choices"][0]["finish_reason"] == "stop"
    assert backend.state_store.uncleared_violations() == []
    assert backend.state_store.unfinished_runs() == []


async def test_caller_disconnect_of_running_review_is_latched_not_silent(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_slow", progress_silence_s=1.0)
    holder = asyncio.create_task(backend.chat_completions(first_request()))
    await _started(backend)
    await asyncio.sleep(0.3)
    holder.cancel()  # the caller went away mid-run
    with pytest.raises(asyncio.CancelledError):
        await holder
    detail = [v.detail for v in backend.state_store.uncleared_violations()]
    assert len(detail) == 1 and "aborted:cancelled" in detail[0]
    with pytest.raises(CodexNotVerifiedError):
        await backend.chat_completions(first_request())


async def test_stalled_holder_fails_and_waiter_fails_explicitly(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_stall", progress_silence_s=0.5)
    holder = asyncio.create_task(backend.chat_completions(first_request()))
    await _started(backend)
    waiter = asyncio.create_task(backend.chat_completions(first_request()))
    results = await asyncio.gather(holder, waiter, return_exceptions=True)
    assert isinstance(results[0], CodexStalled)
    # Queued behind a run that then latched: refused at the post-slot recheck.
    assert isinstance(results[1], CodexNotVerifiedError)


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="POSIX only: SIGSTOP")
async def test_sigstopped_process_is_stopped_as_review_failed(tmp_path: Path) -> None:
    backend = make(tmp_path, "relay_slow", progress_silence_s=0.6)
    pids: list[int] = []
    real = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        proc = await real(*args, **kwargs)
        pids.append(proc.pid)
        return proc

    backend_mod = sys.modules["lexora.backends.codex"]
    backend_mod.asyncio.create_subprocess_exec = spy  # type: ignore[attr-defined]
    try:
        task = asyncio.create_task(backend.chat_completions(first_request()))
        while not pids:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        os.kill(pids[0], signal.SIGSTOP)
        with pytest.raises(CodexStalled) as exc:
            await task
        assert exc.value.reason == "review_failed"
    finally:
        backend_mod.asyncio.create_subprocess_exec = real  # type: ignore[attr-defined]
    assert not isinstance(exc.value, CodexUnverifiableRun)
