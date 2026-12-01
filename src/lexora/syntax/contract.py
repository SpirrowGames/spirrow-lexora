"""Wire types and limits of ``POST /v1/syntax/units``.

Each name below mirrors the client contract at spirrow-mindwire ``1baa392``
(``src/spirrow_mindwire/naysayer/gate_input/syntax_client.py``); the docstring of that module is
quoted where a definition comes from it.

Request body::

    {"repo": str, "head_sha": str,
     "files": [{"path": str, "blob_sha": str, "content": str,
                "anchors": [{"start": int, "end": int} | {"gap_after": int}, ...]}]}

Response body (200)::

    {"files": [{"path": str, "blob_sha": str, "status": "ok" | "unparsed" | "no_grammar",
                "ranges": [{"start": int, "end": int, "heading": str}, ...]}],
     "grammar_versions": {lang: version}}
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Union

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

SYNTAX_UNITS_PATH = "/v1/syntax/units"

# "PARSE-CAP (content) and BODY-CAP (serialized HTTP body) are independent (v3.12)":
#     each file   : content <= 1 MiB (UTF-8)
#     each request: content <= 8 MiB, <= 200 files, serialized JSON body <= 12 MiB
MIB = 1024 * 1024
PARSE_CAP_FILE_BYTES = 1 * MIB
PARSE_CAP_REQUEST_BYTES = 8 * MIB
PARSE_CAP_REQUEST_FILES = 200
BODY_CAP_BYTES = 12 * MIB


class FileStatus(StrEnum):
    OK = "ok"
    UNPARSED = "unparsed"
    NO_GRAMMAR = "no_grammar"


class _Strict(BaseModel):
    # A body that is not the contract's shape is refused whole (422), never guessed at.
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpanAnchor(_Strict):
    """``{"start", "end"}``: "a 1-based inclusive run of head lines holding ``+`` lines"."""

    start: StrictInt
    end: StrictInt


class GapAnchor(_Strict):
    """``{"gap_after": k}``: "a deletion-only region sitting between head lines ``k`` and
    ``k+1`` (``k = 0`` is before the first line)"."""

    gap_after: StrictInt


Anchor = Union[SpanAnchor, GapAnchor]


class FileIn(_Strict):
    path: StrictStr
    blob_sha: StrictStr
    content: StrictStr
    anchors: list[Anchor]


class UnitsRequest(_Strict):
    repo: StrictStr
    head_sha: StrictStr
    files: list[FileIn]


class UnitRange(_Strict):
    start: StrictInt
    end: StrictInt
    heading: StrictStr = ""


class FileOut(_Strict):
    path: StrictStr
    blob_sha: StrictStr
    status: FileStatus
    ranges: list[UnitRange] = []


class UnitsResponse(_Strict):
    files: list[FileOut]
    grammar_versions: dict[str, str] = {}


def line_count(content: str) -> int:
    """Lines as git counts them: LF only. The same expression as the client's
    ``ParseFile.line_count`` at ``1baa392``, so both sides agree on ``n``."""
    return content.count("\n") + (1 if content and not content.endswith("\n") else 0)


def git_blob_sha(content: str) -> str:
    """The git blob sha1 of ``content``'s UTF-8 bytes: "``blob_sha`` is echoed back, recomputed
    from the content the server received"."""
    data = content.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def anchor_in_range(anchor: Anchor, n: int) -> bool:
    """``1 <= start <= end <= n`` for a span, ``0 <= gap_after <= n`` for a gap.

    Design v1 §3 (msg-1207) answers a file with an anchor outside this ``unparsed``; the route
    that applies it is not written yet (``tests/syntax/test_contract.py::test_anchor_in_range``
    pins only this predicate)."""
    if isinstance(anchor, SpanAnchor):
        return 1 <= anchor.start <= anchor.end <= n
    return 0 <= anchor.gap_after <= n
