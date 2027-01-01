"""``POST /v1/syntax/units`` (SU-5): the route that joins BODY-CAP, the WORKER and unit selection.

Contract: the module docstring of spirrow-mindwire ``syntax_client.py`` at ``1baa392``
(transcribed in ``docs/design/syntax-units-spec.md``). Where this route and that docstring
disagree, this route is wrong.

Mounted only when ``settings.syntax_units.enabled`` is true; otherwise the path is unknown and
answers 404 before any body is read, so an oversized body on a disabled route is 404, not 413
(``tests/syntax/test_routes.py::test_plain_start_answers_404`` and
``::test_disabled_route_with_oversized_body_is_404``).

One request, in order:

1. BODY-CAP (``body_cap.guard_body``): over 12 MiB is 413 (AC-12,
   ``::test_ac12_body_one_byte_over_cap_is_413``).
2. The body must be the contract's shape (``contract.UnitsRequest``), else 422.
3. Request limits of PARSE-CAP: more than 200 files or more than 8 MiB of content is 413
   (``::test_request_over_file_limit_is_413``). The client splits requests so this never
   happens; the client treats every non-200 as "all files unparsed".
4. Admission (``worker.ParseWorkerPool``): 1 running + 4 queued, else 503
   (``::test_ac11_full_queue_is_503``). The deadline counts from when the request was
   received, waiting time included.
5. While the job runs a watch task waits on ``receive()``; ``http.disconnect`` cancels the job,
   which makes the pool restart the worker (design v3 Obj-2-2, msg-1211).
6. The answer: a worker failure (deadline, crash) makes every file ``unparsed`` with a 200
   (``::test_ac11_timeout_then_next_request_succeeds``). Otherwise each file is ``ok``,
   ``unparsed`` (parse error, anchor out of range, content over 1 MiB) or ``no_grammar``
   (``::test_no_grammar_status``). ``blob_sha`` is always recomputed from the content received,
   never copied from the request (``::test_blob_sha_is_recomputed_from_content``).

Parsing runs only in the worker process: :func:`parse_job` is the worker's parse function.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import MutableMapping
from typing import Any

from pydantic import ValidationError
from starlette.routing import Route

from lexora.syntax import grammars
from lexora.syntax.body_cap import Receive, Send, guard_body, send_status
from lexora.syntax.contract import (
    PARSE_CAP_FILE_BYTES,
    PARSE_CAP_REQUEST_BYTES,
    PARSE_CAP_REQUEST_FILES,
    SYNTAX_UNITS_PATH,
    FileOut,
    FileStatus,
    GapAnchor,
    SpanAnchor,
    UnitRange,
    UnitsRequest,
    UnitsResponse,
    anchor_in_range,
    git_blob_sha,
    line_count,
)
from lexora.syntax.worker import ParseFn, ParseWorkerPool, WorkerBusy


def _anchor_from_dict(d: dict[str, int]) -> SpanAnchor | GapAnchor:
    return GapAnchor(**d) if "gap_after" in d else SpanAnchor(**d)


def parse_job(job: list[dict[str, Any]]) -> list[tuple[str, list[tuple[int, int, str]]]]:
    """Worker-side: ``[(status, [(start, end, heading)])]`` for each file of ``job``.

    ``job`` is ``[{"path", "content", "anchors"}]`` with anchors as plain dicts."""
    from lexora.syntax.units import select_units

    out: list[tuple[str, list[tuple[int, int, str]]]] = []
    for f in job:
        lang = grammars.language_for_path(f["path"])
        if lang is None:
            out.append((FileStatus.NO_GRAMMAR.value, []))
            continue
        content = f["content"]
        anchors = [_anchor_from_dict(a) for a in f["anchors"]]
        n = line_count(content)
        if len(content.encode("utf-8")) > PARSE_CAP_FILE_BYTES or not all(
            anchor_in_range(a, n) for a in anchors
        ):
            out.append((FileStatus.UNPARSED.value, []))
            continue
        try:
            units = select_units(content, lang, anchors)
        except Exception:  # noqa: BLE001 - one file's failure is that file's `unparsed`
            out.append((FileStatus.UNPARSED.value, []))
            continue
        out.append(
            (units.status.value, [(r.start, r.end, r.heading) for r in units.ranges])
        )
    return out


async def _send_json(send: Send, status: int, payload: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class SyntaxUnitsApp:
    """The ASGI endpoint. It owns one :class:`ParseWorkerPool`, started on first use."""

    def __init__(self, parse_fn: ParseFn = parse_job, **pool_kw: Any) -> None:
        self.pool = ParseWorkerPool(parse_fn, **pool_kw)

    def close(self) -> None:
        self.pool.close()

    async def __call__(
        self, scope: MutableMapping[str, Any], receive: Receive, send: Send
    ) -> None:
        received_at = time.monotonic()
        body = await guard_body(scope, receive, send)
        if body is None:
            return
        try:
            req = UnitsRequest.model_validate_json(body)
        except ValidationError:
            await send_status(send, 422, "not the contract's shape")
            return
        content_bytes = sum(len(f.content.encode("utf-8")) for f in req.files)
        if len(req.files) > PARSE_CAP_REQUEST_FILES or content_bytes > PARSE_CAP_REQUEST_BYTES:
            await send_status(send, 413, "request over PARSE-CAP")
            return
        job = [
            {"path": f.path, "content": f.content, "anchors": [a.model_dump() for a in f.anchors]}
            for f in req.files
        ]
        self.pool.start()
        work = asyncio.ensure_future(self.pool.submit(job, received_at=received_at))

        async def watch() -> None:
            while True:
                message = await receive()
                if message.get("type") == "http.disconnect":
                    work.cancel()
                    return

        watcher = asyncio.ensure_future(watch())
        try:
            result = await work
        except WorkerBusy:
            await send_status(send, 503, "queue full")
            return
        except asyncio.CancelledError:
            if watcher.done():  # the client went away; nobody to answer
                return
            raise
        finally:
            watcher.cancel()
            try:
                await watcher
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if result.ok:
            per_file = result.value
        else:
            per_file = [(FileStatus.UNPARSED.value, [])] * len(req.files)
        resp = UnitsResponse(
            files=[
                FileOut(
                    path=f.path,
                    blob_sha=git_blob_sha(f.content),
                    status=FileStatus(status),
                    ranges=[UnitRange(start=a, end=b, heading=h) for a, b, h in ranges],
                )
                for f, (status, ranges) in zip(req.files, per_file, strict=True)
            ],
            grammar_versions=grammars.grammar_versions(),
        )
        await _send_json(send, 200, json.dumps(resp.model_dump(mode="json")).encode("utf-8"))


def install(app: Any, enabled: bool, **kw: Any) -> SyntaxUnitsApp | None:
    """Mount the route on ``app`` when ``enabled``; return the endpoint (or ``None``)."""
    if not enabled:
        return None
    endpoint = SyntaxUnitsApp(**kw)
    app.router.routes.append(Route(SYNTAX_UNITS_PATH, endpoint=endpoint, methods=["POST"]))
    return endpoint
