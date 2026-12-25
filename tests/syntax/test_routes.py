"""SU-5: ``POST /v1/syntax/units`` end to end over HTTP (ASGI)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import httpx
import pytest
from fastapi import FastAPI

from lexora.config import Settings
from lexora.main import create_app
from lexora.syntax import grammars
from lexora.syntax.contract import BODY_CAP_BYTES, SYNTAX_UNITS_PATH, git_blob_sha
from lexora.syntax.routes import SyntaxUnitsApp, install, parse_job

PY = "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n        return 2\n"


def hang_or_parse(job: list) -> object:
    """Worker parse function for the tests: a file named ``hang.py`` sleeps past any deadline."""
    if any(f["path"] == "hang.py" for f in job):
        time.sleep(60)
    return parse_job(job)


def crash_or_parse(job: list) -> object:
    """Worker parse function for the tests: a file named ``crash.py`` kills the worker process."""
    if any(f["path"] == "crash.py" for f in job):
        os._exit(3)
    return parse_job(job)


def _sized(nbytes: int, *, head: str = "", multibyte: bool = False) -> str:
    """``head`` padded to exactly ``nbytes`` UTF-8 bytes; with ``multibyte`` the padding is
    two-byte ``é`` so the character count is well below the byte count."""
    rest = nbytes - len(head.encode("utf-8"))
    assert rest >= 0
    if multibyte:
        pad = "\u00e9" * (rest // 2) + "a" * (rest % 2)
    else:
        pad = "a" * rest
    out = head + pad
    assert len(out.encode("utf-8")) == nbytes
    return out


def _raw(body: dict) -> bytes:
    # non-ASCII stays UTF-8 on the wire, so the body size tracks the content bytes
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _file(path: str = "a.py", content: str = PY, anchors=None, blob_sha: str | None = None):
    return {
        "path": path,
        "blob_sha": blob_sha if blob_sha is not None else git_blob_sha(content),
        "content": content,
        "anchors": anchors if anchors is not None else [{"start": 3, "end": 3}],
    }


def _body(*files) -> dict:
    return {"repo": "o/r", "head_sha": "h" * 40, "files": list(files)}


@pytest.fixture
async def mounted():
    """A bare app with only the route mounted, and its endpoint (closed afterwards)."""
    made: list[SyntaxUnitsApp] = []

    def make(**kw):
        app = FastAPI()
        ep = install(app, True, **kw)
        assert ep is not None
        made.append(ep)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
        return client, ep

    yield make
    for ep in made:
        ep.close()


def _plain_client() -> httpx.AsyncClient:
    app = create_app(Settings())
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


# -- default off -------------------------------------------------------------------------------
def test_syntax_units_is_off_by_default():
    assert Settings().syntax_units.enabled is False


async def test_plain_start_answers_404():
    async with _plain_client() as c:
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
    assert r.status_code == 404


async def test_disabled_route_with_oversized_body_is_404():
    async with _plain_client() as c:
        r = await c.post(
            SYNTAX_UNITS_PATH,
            content=b"x" * (BODY_CAP_BYTES + 1),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 404


def test_enabled_setting_mounts_the_route():
    app = create_app(Settings(syntax_units={"enabled": True}))
    try:
        assert any(getattr(rt, "path", None) == SYNTAX_UNITS_PATH for rt in app.router.routes)
    finally:
        app.state.syntax_units.close()


# -- contract ----------------------------------------------------------------------------------
async def test_ok_response_has_contract_shape(mounted):
    c, _ = mounted()
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
    assert r.status_code == 200
    data = r.json()
    assert set(data) == {"files", "grammar_versions"}
    assert data["grammar_versions"] == grammars.grammar_versions()
    (f,) = data["files"]
    assert f["path"] == "a.py" and f["status"] == "ok"
    assert f["ranges"] == [{"start": 2, "end": 3, "heading": "class A:"}]


async def test_no_grammar_status(mounted):
    c, _ = mounted()
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file(path="a.cpp", content="int x;\n",
                                                             anchors=[{"start": 1, "end": 1}])))
    assert r.status_code == 200
    (f,) = r.json()["files"]
    assert f["status"] == "no_grammar" and f["ranges"] == []


async def test_parse_error_and_out_of_range_anchor_are_unparsed(mounted):
    c, _ = mounted()
    async with c:
        r = await c.post(
            SYNTAX_UNITS_PATH,
            json=_body(
                _file(path="bad.py", content="def f(:\n", anchors=[{"start": 1, "end": 1}]),
                _file(path="far.py", anchors=[{"start": 99, "end": 99}]),
            ),
        )
    assert r.status_code == 200
    assert [f["status"] for f in r.json()["files"]] == ["unparsed", "unparsed"]


async def test_blob_sha_is_recomputed_from_content(mounted):
    """AC-6 server side (Obj-18-1): the echoed sha is the received content's, not the request's."""
    c, _ = mounted()
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file(blob_sha="0" * 40)))
    (f,) = r.json()["files"]
    assert f["blob_sha"] == git_blob_sha(PY) != "0" * 40


async def test_malformed_body_is_422(mounted):
    c, _ = mounted()
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, json={"repo": "o/r"})
    assert r.status_code == 422


async def test_request_over_file_limit_is_413(mounted):
    c, _ = mounted()
    files = [_file(path=f"f{i}.txt", content="", anchors=[]) for i in range(201)]
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(*files))
    assert r.status_code == 413


# -- PARSE-CAP content byte limits over HTTP (gate round 1, Obj-1-1) ------------------------
def _py_of(nbytes: int, *, multibyte: bool) -> str:
    # a valid Python file: PY, then a trailing comment padded to exactly ``nbytes`` bytes
    return _sized(nbytes - 1, head=PY + "# ", multibyte=multibyte) + "\n"


@pytest.mark.parametrize("multibyte", [False, True])
async def test_file_exactly_1mib_is_parsed(mounted, multibyte):
    from lexora.syntax.contract import PARSE_CAP_FILE_BYTES

    c, _ = mounted()
    big = _py_of(PARSE_CAP_FILE_BYTES, multibyte=multibyte)
    assert len(big.encode("utf-8")) == PARSE_CAP_FILE_BYTES
    async with c:
        r = await c.post(
            SYNTAX_UNITS_PATH,
            content=_raw(_body(_file(path="big.py", content=big), _file())),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 200
    assert [f["status"] for f in r.json()["files"]] == ["ok", "ok"]


@pytest.mark.parametrize("multibyte", [False, True])
async def test_file_one_byte_over_1mib_is_unparsed_sibling_ok(mounted, multibyte):
    from lexora.syntax.contract import PARSE_CAP_FILE_BYTES

    c, _ = mounted()
    big = _py_of(PARSE_CAP_FILE_BYTES + 1, multibyte=multibyte)
    if multibyte:
        # a character count would pass this file: the limit has to be in bytes
        assert len(big) < PARSE_CAP_FILE_BYTES
    async with c:
        r = await c.post(
            SYNTAX_UNITS_PATH,
            content=_raw(_body(_file(), _file(path="big.py", content=big), _file(path="c.py"))),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 200
    files = r.json()["files"]
    assert [f["status"] for f in files] == ["ok", "unparsed", "ok"]
    assert [f["path"] for f in files] == ["a.py", "big.py", "c.py"]
    assert files[1]["ranges"] == []


def _aggregate_files(total: int, *, multibyte: bool) -> list[dict]:
    """``.txt`` files (no grammar, so no parse cost) whose contents total ``total`` UTF-8 bytes,
    each at most 1 MiB."""
    from lexora.syntax.contract import PARSE_CAP_FILE_BYTES

    sizes = []
    left = total
    while left > 0:
        sizes.append(min(PARSE_CAP_FILE_BYTES, left))
        left -= sizes[-1]
    return [
        _file(path=f"f{i}.txt", content=_sized(n, multibyte=multibyte), anchors=[])
        for i, n in enumerate(sizes)
    ]


@pytest.mark.parametrize("multibyte", [False, True])
async def test_request_content_exactly_8mib_is_not_413(mounted, multibyte):
    from lexora.syntax.contract import PARSE_CAP_REQUEST_BYTES

    c, _ = mounted()
    files = _aggregate_files(PARSE_CAP_REQUEST_BYTES, multibyte=multibyte)
    raw = _raw(_body(*files))
    assert len(raw) <= BODY_CAP_BYTES
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 200
    assert {f["status"] for f in r.json()["files"]} == {"no_grammar"}


@pytest.mark.parametrize("multibyte", [False, True])
async def test_request_content_one_byte_over_8mib_is_413(mounted, multibyte):
    from lexora.syntax.contract import PARSE_CAP_REQUEST_BYTES

    c, _ = mounted()
    files = _aggregate_files(PARSE_CAP_REQUEST_BYTES + 1, multibyte=multibyte)
    raw = _raw(_body(*files))
    # below the 12 MiB body cap, so it is the content limit that answers, not SU-2's guard
    assert len(raw) < BODY_CAP_BYTES
    if multibyte:
        assert sum(len(f["content"]) for f in files) < PARSE_CAP_REQUEST_BYTES
    async with c:
        r = await c.post(SYNTAX_UNITS_PATH, content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 413


# -- AC-12 over HTTP ---------------------------------------------------------------------------
async def test_ac12_body_one_byte_over_cap_is_413(mounted):
    c, _ = mounted()
    async with c:
        r = await c.post(
            SYNTAX_UNITS_PATH,
            content=b" " * (BODY_CAP_BYTES + 1),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 413


async def test_ac12_body_exactly_cap_is_not_413(mounted):
    c, _ = mounted()
    raw = json.dumps(_body(_file())).encode()
    body = raw + b" " * (BODY_CAP_BYTES - len(raw))
    assert len(body) == BODY_CAP_BYTES
    async with c:
        r = await c.post(
            SYNTAX_UNITS_PATH, content=body, headers={"content-type": "application/json"}
        )
    assert r.status_code == 200


# -- AC-11 over HTTP ---------------------------------------------------------------------------
async def test_ac11_timeout_then_next_request_succeeds(mounted):
    """Obj-18-2: a request past its deadline comes back all `unparsed`; the worker is killed,
    reaped and replaced; the next request succeeds on the new worker."""
    c, ep = mounted(parse_fn=hang_or_parse, deadline_s=3.0)
    async with c:
        r0 = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
        assert r0.status_code == 200 and r0.json()["files"][0]["status"] == "ok"
        old_pid = ep.pool.worker_pid
        assert old_pid is not None
        r1 = await c.post(SYNTAX_UNITS_PATH, json=_body(_file(path="hang.py"), _file()))
        assert r1.status_code == 200
        assert [f["status"] for f in r1.json()["files"]] == ["unparsed", "unparsed"]
        assert ep.pool.restarts == 1
        new_pid = ep.pool.worker_pid
        assert new_pid is not None and new_pid != old_pid
        if sys.platform != "win32":
            # reaped: the old child is no longer ours to wait for (no zombie left)
            with pytest.raises(ChildProcessError):
                os.waitpid(old_pid, os.WNOHANG)
        r2 = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
    assert r2.status_code == 200 and r2.json()["files"][0]["status"] == "ok"
    assert ep.pool.worker_pid == new_pid


async def test_worker_crash_is_all_unparsed_then_next_request_succeeds(mounted):
    """Gate round 1, Obj-1-2: a worker that exits mid-job gives a 200 with every file
    `unparsed`, in request order; the worker is replaced and the next request succeeds."""
    c, ep = mounted(parse_fn=crash_or_parse, deadline_s=20.0)
    async with c:
        r0 = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
        assert r0.status_code == 200 and r0.json()["files"][0]["status"] == "ok"
        old_pid = ep.pool.worker_pid
        r1 = await c.post(
            SYNTAX_UNITS_PATH,
            json=_body(_file(), _file(path="crash.py"), _file(path="n.txt", content="x")),
        )
        assert r1.status_code == 200
        files = r1.json()["files"]
        assert [f["path"] for f in files] == ["a.py", "crash.py", "n.txt"]
        assert [f["status"] for f in files] == ["unparsed", "unparsed", "unparsed"]
        assert all(f["ranges"] == [] for f in files)
        assert ep.pool.restarts == 1
        assert ep.pool.worker_pid is not None and ep.pool.worker_pid != old_pid
        r2 = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
    assert r2.status_code == 200 and r2.json()["files"][0]["status"] == "ok"


async def test_ac11_full_queue_is_503(mounted):
    """1 running + 4 queued first; only then one more request, which gets 503."""
    c, ep = mounted(parse_fn=hang_or_parse, deadline_s=20.0)
    async with c:
        pending = [
            asyncio.ensure_future(c.post(SYNTAX_UNITS_PATH, json=_body(_file(path="hang.py"))))
            for _ in range(5)
        ]
        end = time.monotonic() + 15
        while not (ep.pool.running == 1 and ep.pool.queued == 4):
            assert time.monotonic() < end, (ep.pool.running, ep.pool.queued)
            await asyncio.sleep(0.05)
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
        assert r.status_code == 503
        ep.close()  # stop the hanging worker; the pending requests come back unparsed
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def test_ac11_deadline_counts_waiting_time(mounted):
    """A request queued behind a hanging one comes back `unparsed` at its own deadline."""
    c, ep = mounted(parse_fn=hang_or_parse, deadline_s=2.0)
    async with c:
        first = asyncio.ensure_future(
            c.post(SYNTAX_UNITS_PATH, json=_body(_file(path="hang.py")))
        )
        end = time.monotonic() + 15
        while ep.pool.running != 1:
            assert time.monotonic() < end
            await asyncio.sleep(0.05)
        t0 = time.monotonic()
        r = await c.post(SYNTAX_UNITS_PATH, json=_body(_file()))
        waited = time.monotonic() - t0
        await first
    assert r.status_code == 200 and r.json()["files"][0]["status"] == "unparsed"
    assert waited < 4.0


async def test_client_disconnect_cancels_job_and_restarts_worker():
    """Design v3 Obj-2-2 (msg-1211): a disconnect while the job runs cancels it, the worker is
    replaced, nothing is answered, and no watch task is left behind."""
    ep = SyntaxUnitsApp(parse_fn=hang_or_parse, deadline_s=30.0)
    try:
        body = json.dumps(_body(_file(path="hang.py"))).encode()
        sent: list[dict] = []
        state = {"n": 0}

        async def receive():
            state["n"] += 1
            if state["n"] == 1:
                return {"type": "http.request", "body": body, "more_body": False}
            while ep.pool.running != 1:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.2)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        before = asyncio.all_tasks()
        t0 = time.monotonic()
        await ep({"type": "http", "headers": []}, receive, send)
        assert time.monotonic() - t0 < 20
        assert sent == []
        assert ep.pool.restarts == 1
        assert ep.pool.running == 0 and ep.pool.queued == 0
        assert asyncio.all_tasks() - before == set()
    finally:
        ep.close()
