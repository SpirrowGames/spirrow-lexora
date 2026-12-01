"""BODY-CAP: the serialized HTTP body of ``POST /v1/syntax/units`` is at most 12 MiB.

AC-12, server side (thread T-syntax-units-api, opening message msg-1206): "a body of 12 MiB +
1 byte gets 413". Two checks, both before any JSON parsing (design v1 §3, msg-1207):

1. a declared ``Content-Length`` over the cap is refused without reading the body;
2. the body is then read while counting bytes, and reading stops at the first chunk that takes
   the count over the cap, so a chunked body or a ``Content-Length`` that understates the body
   is refused the same way.

Exactly 12 MiB is accepted. Both outcomes are pinned by
``tests/syntax/test_body_cap.py::test_exactly_cap_is_read_and_one_byte_over_is_413``.

What this module does not decide: the admission slot, the deadline and the disconnect watch
(design v2/v3 Obj-1-2 / Obj-2-2) belong to the route and the worker pool, which wait for the
read-back of the v3.11 WORKER clause.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from lexora.syntax.contract import BODY_CAP_BYTES

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


class BodyTooLarge(Exception):
    """The body is over the cap (declared or counted)."""


class BadContentLength(Exception):
    """``Content-Length`` is present but not a single non-negative decimal integer."""


class ClientDisconnected(Exception):
    """The client went away before the body was complete."""


def declared_length(headers: list[tuple[bytes, bytes]]) -> int | None:
    """The ``Content-Length`` an ASGI scope declares, or ``None`` when there is none."""
    values = [v for k, v in headers if k.lower() == b"content-length"]
    if not values:
        return None
    if len(set(values)) != 1 or not values[0].strip().isdigit():
        raise BadContentLength(repr(values))
    return int(values[0].strip())


def check_declared_length(headers: list[tuple[bytes, bytes]], cap: int = BODY_CAP_BYTES) -> None:
    """Refuse a declared length over ``cap`` before a byte of the body is read."""
    n = declared_length(headers)
    if n is not None and n > cap:
        raise BodyTooLarge(f"declared {n} > {cap}")


async def read_capped_body(receive: Receive, cap: int = BODY_CAP_BYTES) -> bytes:
    """Read the whole body, refusing it at the first chunk that takes it over ``cap``."""
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        kind = message.get("type")
        if kind == "http.disconnect":
            raise ClientDisconnected()
        if kind != "http.request":
            continue
        chunk = message.get("body", b"") or b""
        total += len(chunk)
        if total > cap:
            raise BodyTooLarge(f"read {total} > {cap}")
        chunks.append(chunk)
        if not message.get("more_body", False):
            return b"".join(chunks)


async def send_status(send: Send, status: int, detail: str) -> None:
    """A small JSON error answer. The client treats every non-200 as "all files unparsed"."""
    body = ('{"detail":"%s"}' % detail).encode("ascii")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def guard_body(
    scope: MutableMapping[str, Any], receive: Receive, send: Send, cap: int = BODY_CAP_BYTES
) -> bytes | None:
    """Apply BODY-CAP to one request. Returns the body, or ``None`` after answering it
    (413 over the cap, 400 for a malformed ``Content-Length``; nothing on a disconnect)."""
    try:
        check_declared_length(list(scope.get("headers", [])), cap)
        return await read_capped_body(receive, cap)
    except BodyTooLarge:
        await send_status(send, 413, "body too large")
    except BadContentLength:
        await send_status(send, 400, "bad content-length")
    except ClientDisconnected:
        pass
    return None
