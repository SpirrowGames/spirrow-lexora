"""Progress watchdog for ``codex exec --json`` (S0 stage 1, check 3).

T-naysayer-tool-roundtrip-s0, design v2 §2 check 3 (Bohr msg-1285; go
msg-1288). The run is judged by *progress*, not by elapsed time: a review
that keeps producing new content is never cut, however long it takes
(Takahito's premise 3); a run that produces no progress for ``silence_s``
is stopped and fails (``CodexNoProgress``, never an answer).

What counts as progress (design v2, verbatim intent):

* a well-formed JSON event on stdout whose canonical content (the whole
  event, keys sorted) has not been seen before in this process -- a new
  reasoning-summary delta, a new text delta, a completed item, the final
  envelope;
* NOT a repeat of an event already seen (same type and same content hash),
* NOT a keepalive, a reconnect or a retry notice (``NON_PROGRESS_TYPES``),
* NOT a non-JSON line, and NOT stderr output,
* NOT "the stream is still open": silence is never progress.

This module only reads. It does not kill the process: the caller's existing
``except BaseException`` path (``codex._kill_and_reap``) does that when
``CodexNoProgress`` propagates. ``CodexBackend._execute`` uses it only when
``progress_silence_s`` is set (``CodexSettings.progress_silence_s``, unset by
default); otherwise the old ``communicate()`` path runs.

Whether codex 0.160.0 emits progress at bounded intervals during long
reasoning is NOT established by this module or its tests (they use a fake
CLI); that is the stage-2 measurement, and check 3 stays unconfirmed until
then (msg-1287).

Each rule above is pinned in ``tests/backends/test_codex_watchdog.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from lexora.backends.base import BackendError

#: Event types that never reset the clock even when their content is new:
#: keepalives and the CLI's stream reconnect / retry notices (codex reports
#: those as ``error`` events whose message says it is reconnecting).
NON_PROGRESS_TYPES = frozenset({"keepalive", "ping", "heartbeat", "error", "stream_error", "reconnect", "retry"})

#: Longest stdout line accepted (matches ``CodexBackend._execute``'s
#: subprocess ``limit``).
LINE_LIMIT = 4 * 1024 * 1024


class CodexNoProgress(BackendError):
    """No progress event for ``silence_s``: the run failed (``review_failed``).

    Deliberately a plain ``BackendError`` (not ``BackendTimeoutError``): a
    stalled run is not retried against the subscription window, and it never
    yields an answer.
    """

    reason = "review_failed"


@dataclass
class ProgressTracker:
    """Decides, line by line, whether stdout carried progress."""

    seen: set[str] = field(default_factory=set)
    progress_events: int = 0

    def feed(self, line: bytes) -> bool:
        """True when ``line`` is a progress event (see the module docstring)."""
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            return False
        try:
            obj = json.loads(text)
        except ValueError:
            return False
        if not isinstance(obj, dict):
            return False
        etype = str(obj.get("type", ""))
        msg = obj.get("msg")
        if isinstance(msg, dict) and not etype:
            etype = str(msg.get("type", ""))
        if etype in NON_PROGRESS_TYPES:
            return False
        digest = hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if digest in self.seen:
            return False
        self.seen.add(digest)
        self.progress_events += 1
        return True


async def communicate_with_progress(
    process: asyncio.subprocess.Process,
    stdin_data: bytes,
    silence_s: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    tracker: ProgressTracker | None = None,
) -> tuple[bytes, bytes]:
    """Like ``process.communicate(stdin_data)``, minus any overall time limit,
    plus a progress watchdog.

    Returns ``(stdout, stderr)`` once stdout reaches EOF and the process has
    exited. Raises ``CodexNoProgress`` when ``silence_s`` passes without a
    progress event (measured from the start, then from the last progress
    event). Does not kill the process; the caller does.
    """
    if silence_s <= 0:
        raise ValueError("silence_s must be positive")
    tracker = tracker if tracker is not None else ProgressTracker()
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None

    async def _write() -> None:
        assert process.stdin is not None
        try:
            process.stdin.write(stdin_data)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    stderr_task = asyncio.ensure_future(process.stderr.read())
    stdin_task = asyncio.ensure_future(_write())
    out = bytearray()
    last_progress = clock()
    try:
        while True:
            remaining = silence_s - (clock() - last_progress)
            if remaining <= 0:
                raise CodexNoProgress(
                    f"codex exec made no progress for {silence_s}s "
                    f"({tracker.progress_events} progress event(s) before that)"
                )
            try:
                line = await asyncio.wait_for(process.stdout.readline(), timeout=remaining)
            except asyncio.TimeoutError:
                continue  # re-evaluated at the top: raises CodexNoProgress
            if not line:
                break  # EOF
            out += line
            if tracker.feed(line):
                last_progress = clock()
        # stdout is closed; a process that then neither exits nor closes
        # stderr makes no progress either, so the same budget applies.
        try:
            async with asyncio.timeout(silence_s):
                await stdin_task
                stderr_b = await stderr_task
                await process.wait()
        except TimeoutError as exc:
            raise CodexNoProgress(f"codex exec did not exit within {silence_s}s of closing stdout") from exc
        return bytes(out), stderr_b
    finally:
        for task in (stdin_task, stderr_task):
            if not task.done():
                task.cancel()
