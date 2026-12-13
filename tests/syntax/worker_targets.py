"""Module-level parse functions for ``test_worker.py`` (picklable by reference under spawn)."""

from __future__ import annotations

import os
import time


def target(job: dict) -> object:
    kind = job.get("kind")
    if kind == "echo":
        return {"echo": job.get("value"), "pid": os.getpid()}
    if kind == "hang":
        time.sleep(job.get("seconds", 60))
        return {"late": True}
    if kind == "crash":
        os._exit(3)
    if kind == "oom":
        blob = bytearray(job.get("bytes", 1024 * 1024 * 1024))
        return len(blob)
    if kind == "raise":
        raise ValueError("bad file")
    raise AssertionError(kind)
