"""Progress watchdog (S0 stage 1, check 3) against a fake ``codex exec``.

Time is scaled down: ``silence_s`` is a fraction of a second, and "a long
review" is one that runs many times longer than ``silence_s`` while emitting
new content. The real 30-minute run and codex's own event cadence are stage-2
measurements (msg-1287), not claims of these tests.
"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap

import pytest

from lexora.backends.codex_watchdog import CodexNoProgress, ProgressTracker, communicate_with_progress

SILENCE = 0.6

# Fake CLI: reads stdin, then plays a script of (delay_s, line) pairs given
# as JSON in argv[1]; a line of null means "sleep forever" (a hung process).
FAKE = textwrap.dedent(
    """
    import json, sys, time
    sys.stdin.read()
    for delay, line in json.loads(sys.argv[1]):
        time.sleep(delay)
        if line is None:
            time.sleep(3600)
        sys.stdout.write(line + "\\n")
        sys.stdout.flush()
    """
)


async def _spawn(script: list[tuple[float, str | None]]) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        FAKE,
        json.dumps(script),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def _run(script: list[tuple[float, str | None]]) -> tuple[bytes, bytes]:
    proc = await _spawn(script)
    try:
        return await communicate_with_progress(proc, b"prompt", SILENCE)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def _ev(i: int) -> str:
    return json.dumps({"type": "item.updated", "item": {"type": "reasoning", "text": f"step {i}"}})


async def test_slow_new_content_far_past_silence_is_not_cut() -> None:
    # 12 new events, 0.3s apart: ~3.6s total, six times the silence budget.
    script = [(0.3, _ev(i)) for i in range(12)] + [(0.0, json.dumps({"type": "turn.completed"}))]
    out, _ = await _run(script)
    assert out.count(b"\n") == 13


async def test_repeated_identical_event_is_cut() -> None:
    same = _ev(0)
    script = [(0.0, same)] + [(0.2, same) for _ in range(40)]
    with pytest.raises(CodexNoProgress) as exc:
        await _run(script)
    assert exc.value.reason == "review_failed"


async def test_keepalive_and_reconnect_do_not_count() -> None:
    script = [(0.0, _ev(0))] + [
        (0.2, json.dumps({"type": t, "n": i}))
        for i in range(20)
        for t in ("keepalive", "error")
    ]
    with pytest.raises(CodexNoProgress):
        await _run(script)


async def test_non_json_lines_do_not_count() -> None:
    script = [(0.0, _ev(0))] + [(0.2, f"plain text {i}") for i in range(20)]
    with pytest.raises(CodexNoProgress):
        await _run(script)


async def test_hung_process_is_cut() -> None:
    # Stands in for SIGSTOP / deadlock: the process stays alive and silent.
    script: list[tuple[float, str | None]] = [(0.0, _ev(0)), (0.0, None)]
    with pytest.raises(CodexNoProgress):
        await _run(script)


async def test_silent_from_the_start_is_cut() -> None:
    with pytest.raises(CodexNoProgress):
        await _run([(0.0, None)])


async def test_open_but_silent_stream_is_not_progress() -> None:
    # The pipe stays open the whole time; that alone never resets the clock.
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(CodexNoProgress):
        await _run([(0.0, _ev(0)), (0.0, None)])
    assert loop.time() - start < SILENCE * 4


def test_tracker_rules() -> None:
    t = ProgressTracker()
    assert t.feed(_ev(1).encode())
    assert not t.feed(_ev(1).encode())  # repeat
    # Same content, different key order: still a repeat.
    a = json.dumps({"type": "x", "a": 1, "b": 2}).encode()
    b = json.dumps({"b": 2, "a": 1, "type": "x"}).encode()
    assert t.feed(a) and not t.feed(b)
    assert not t.feed(b"")
    assert not t.feed(b"not json")
    assert not t.feed(b"[1, 2]")
    assert not t.feed(json.dumps({"type": "keepalive", "n": 9}).encode())
    assert not t.feed(json.dumps({"msg": {"type": "error"}}).encode())
    assert t.feed(json.dumps({"msg": {"type": "agent_message_delta", "delta": "x"}}).encode())
    assert t.progress_events == 3


async def test_silence_must_be_positive() -> None:
    proc = await _spawn([(0.0, _ev(0))])
    try:
        with pytest.raises(ValueError):
            await communicate_with_progress(proc, b"", 0)
    finally:
        proc.kill()
        await proc.wait()
