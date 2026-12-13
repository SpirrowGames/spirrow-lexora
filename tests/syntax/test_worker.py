"""AC-11, server side: the WORKER clause of design v3.11 / v3.12 (msg-1229, msg-1230)."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

from lexora.syntax.worker import (
    WORKER_DEADLINE_S,
    WORKER_MAX_QUEUED,
    WORKER_MAX_RUNNING,
    WORKER_RLIMIT_AS_BYTES,
    ParseWorkerPool,
    WorkerBusy,
)
from tests.syntax.worker_targets import target


@pytest.fixture
async def pool_factory():
    pools: list[ParseWorkerPool] = []

    def make(**kw) -> ParseWorkerPool:
        p = ParseWorkerPool(target, **kw)
        p.start()
        pools.append(p)
        return p

    yield make
    for p in pools:
        p.close()


async def _until(pred, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


def test_clause_constants():
    assert WORKER_MAX_RUNNING == 1
    assert WORKER_MAX_QUEUED == 4
    assert WORKER_DEADLINE_S == 30.0
    assert WORKER_RLIMIT_AS_BYTES == 512 * 1024 * 1024


async def test_echo_runs_in_a_separate_process(pool_factory):
    import os

    pool = pool_factory(deadline_s=30)
    res = await pool.submit({"kind": "echo", "value": 7})
    assert res.ok and res.value["echo"] == 7
    assert res.value["pid"] != os.getpid()


async def test_parse_exception_is_unparsed_without_restart(pool_factory):
    pool = pool_factory(deadline_s=30)
    res = await pool.submit({"kind": "raise"})
    assert not res.ok and "ValueError" in res.reason
    assert pool.restarts == 0
    assert (await pool.submit({"kind": "echo", "value": 1})).ok


async def test_full_queue_sixth_request_is_busy(pool_factory):
    # v3.12 AC-11 change: first set up 1 running + 4 waiting, only then send one more.
    pool = pool_factory(deadline_s=30)
    tasks = [asyncio.create_task(pool.submit({"kind": "hang", "seconds": 60}))]
    await _until(lambda: pool.running == 1)
    tasks += [
        asyncio.create_task(pool.submit({"kind": "echo", "value": i})) for i in range(4)
    ]
    await _until(lambda: pool.running == 1 and pool.queued == 4)
    with pytest.raises(WorkerBusy):
        await pool.submit({"kind": "echo", "value": "sixth"})
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def test_deadline_counts_waiting_time(pool_factory):
    pool = pool_factory(deadline_s=30)
    hang = asyncio.create_task(pool.submit({"kind": "hang", "seconds": 60}))
    await _until(lambda: pool.running == 1)
    # Received 29.5 s ago: only 0.5 s of its 30 s deadline is left, all of it spent waiting.
    received = time.monotonic() - 29.5
    res = await pool.submit({"kind": "echo", "value": 1}, received_at=received)
    assert not res.ok and "queued" in res.reason
    assert pool.queued == 0
    hang.cancel()
    await asyncio.gather(hang, return_exceptions=True)


async def test_timeout_kills_reaps_and_restarts(pool_factory):
    pool = pool_factory(deadline_s=1.0)
    old_pid = pool.worker_pid
    res = await pool.submit({"kind": "hang", "seconds": 60})
    assert not res.ok and "running" in res.reason
    assert pool.restarts == 1
    assert pool.worker_pid != old_pid
    # The next request succeeds on the restarted worker.
    nxt = await pool.submit({"kind": "echo", "value": "after"})
    assert nxt.ok and nxt.value == {"echo": "after", "pid": pool.worker_pid}


async def test_timeout_reaps_the_killed_worker(pool_factory):
    pool = pool_factory(deadline_s=1.0)
    proc = pool._proc
    await pool.submit({"kind": "hang", "seconds": 60})
    # Process.close() only succeeds on a joined (reaped) process; it leaves _closed set.
    with pytest.raises(ValueError):
        proc.is_alive()


async def test_queued_request_starts_on_the_new_worker(pool_factory):
    pool = pool_factory(deadline_s=2.0)
    hang = asyncio.create_task(pool.submit({"kind": "hang", "seconds": 60}))
    await _until(lambda: pool.running == 1)
    # Received later, so its own deadline outlives the hang's.
    queued = asyncio.create_task(
        pool.submit({"kind": "echo", "value": "q"}, received_at=time.monotonic() + 5)
    )
    assert not (await hang).ok
    res = await queued
    assert res.ok and res.value["pid"] == pool.worker_pid and pool.restarts == 1


async def test_crash_restarts_worker(pool_factory):
    pool = pool_factory(deadline_s=30)
    res = await pool.submit({"kind": "crash"})
    assert not res.ok and pool.restarts == 1
    assert (await pool.submit({"kind": "echo", "value": 2})).ok


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_AS is POSIX only")
async def test_memory_cap_restarts_worker(pool_factory):
    pool = pool_factory(deadline_s=30)
    res = await pool.submit({"kind": "oom", "bytes": 2 * WORKER_RLIMIT_AS_BYTES})
    assert not res.ok and pool.restarts == 1
    assert (await pool.submit({"kind": "echo", "value": 3})).ok


async def test_event_loop_stays_responsive_during_hang(pool_factory):
    pool = pool_factory(deadline_s=3.0)
    hang = asyncio.create_task(pool.submit({"kind": "hang", "seconds": 60}))
    await _until(lambda: pool.running == 1)
    ticks = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:
        await asyncio.sleep(0.01)
        ticks += 1
    assert ticks > 10
    assert not (await hang).ok


async def test_cancelled_caller_does_not_leak_a_late_answer(pool_factory):
    pool = pool_factory(deadline_s=30)
    t = asyncio.create_task(pool.submit({"kind": "hang", "seconds": 1}))
    await _until(lambda: pool.running == 1)
    t.cancel()
    await asyncio.gather(t, return_exceptions=True)
    res = await pool.submit({"kind": "echo", "value": "fresh"})
    assert res.ok and res.value["echo"] == "fresh"
