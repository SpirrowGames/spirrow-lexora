"""BODY-CAP (AC-12, server side): 12 MiB is read, 12 MiB + 1 byte gets 413."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from lexora.syntax.body_cap import (
    BadContentLength,
    BodyTooLarge,
    ClientDisconnected,
    check_declared_length,
    guard_body,
    read_capped_body,
)
from lexora.syntax.contract import BODY_CAP_BYTES, MIB


def _receiver(chunks: list[bytes], *, then_disconnect: bool = False) -> tuple[Any, dict[str, int]]:
    messages: list[dict[str, Any]] = [
        {
            "type": "http.request",
            "body": c,
            "more_body": i < len(chunks) - 1 or then_disconnect,
        }
        for i, c in enumerate(chunks)
    ]
    if then_disconnect:
        messages.append({"type": "http.disconnect"})
    pulled = {"n": 0}

    async def receive() -> dict[str, Any]:
        m = messages[pulled["n"]]
        pulled["n"] += 1
        return m

    return receive, pulled


async def _echo_length_app(scope: Any, receive: Any, send: Any) -> None:
    # Test-only ASGI app: BODY-CAP in front of a handler that answers the body length.
    body = await guard_body(scope, receive, send)
    if body is None:
        return
    payload = str(len(body)).encode()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": payload})


async def test_exactly_cap_is_read_and_one_byte_over_is_413() -> None:
    transport = httpx.ASGITransport(app=_echo_length_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        ok = await client.post("/v1/syntax/units", content=b"x" * BODY_CAP_BYTES)
        assert ok.status_code == 200
        assert ok.text == str(12 * MIB)
        over = await client.post("/v1/syntax/units", content=b"x" * (BODY_CAP_BYTES + 1))
        assert over.status_code == 413


async def test_chunked_body_over_cap_stops_at_the_crossing_chunk() -> None:
    chunks = [b"x" * MIB] * 12 + [b"y", b"never-read"]
    receive, pulled = _receiver(chunks)
    with pytest.raises(BodyTooLarge):
        await read_capped_body(receive)
    assert pulled["n"] == 13  # the chunk after the crossing one is never pulled


async def test_understated_content_length_is_still_counted() -> None:
    async def app_with_lying_header(scope: Any, receive: Any, send: Any) -> None:
        scope = dict(scope, headers=[(b"content-length", b"10")])
        await _echo_length_app(scope, receive, send)

    transport = httpx.ASGITransport(app=app_with_lying_header)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        r = await client.post("/v1/syntax/units", content=b"x" * (BODY_CAP_BYTES + 1))
    assert r.status_code == 413


def test_declared_length_over_cap_is_refused_before_reading() -> None:
    with pytest.raises(BodyTooLarge):
        check_declared_length([(b"content-length", str(BODY_CAP_BYTES + 1).encode())])
    check_declared_length([(b"content-length", str(BODY_CAP_BYTES).encode())])
    check_declared_length([])


async def test_declared_over_cap_answers_413_without_pulling_the_body() -> None:
    receive, pulled = _receiver([b"x"])
    sent: list[dict[str, Any]] = []

    async def send(m: dict[str, Any]) -> None:
        sent.append(m)

    scope = {"headers": [(b"content-length", str(BODY_CAP_BYTES + 1).encode())]}
    assert await guard_body(scope, receive, send) is None
    assert pulled["n"] == 0
    assert sent[0]["status"] == 413


@pytest.mark.parametrize("value", [[b"abc"], [b"-1"], [b"5", b"6"]], ids=["text", "neg", "two"])
def test_malformed_content_length(value: list[bytes]) -> None:
    with pytest.raises(BadContentLength):
        check_declared_length([(b"content-length", v) for v in value])


async def test_malformed_content_length_answers_400() -> None:
    receive, _ = _receiver([b"x"])
    sent: list[dict[str, Any]] = []

    async def send(m: dict[str, Any]) -> None:
        sent.append(m)

    assert await guard_body({"headers": [(b"content-length", b"zz")]}, receive, send) is None
    assert sent[0]["status"] == 400


async def test_disconnect_while_reading() -> None:
    receive, _ = _receiver([b"x"], then_disconnect=True)
    with pytest.raises(ClientDisconnected):
        await read_capped_body(receive)
