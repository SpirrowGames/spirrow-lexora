"""Wire types of POST /v1/syntax/units against the client contract @ mindwire 1baa392."""

from __future__ import annotations

import hashlib
import subprocess
from typing import Any

import pydantic
import pytest

from lexora.syntax.contract import (
    BODY_CAP_BYTES,
    MIB,
    PARSE_CAP_FILE_BYTES,
    PARSE_CAP_REQUEST_BYTES,
    PARSE_CAP_REQUEST_FILES,
    SYNTAX_UNITS_PATH,
    FileStatus,
    GapAnchor,
    SpanAnchor,
    UnitsRequest,
    UnitsResponse,
    anchor_in_range,
    git_blob_sha,
    line_count,
)


def test_limits_equal_the_client_constants() -> None:
    # syntax_client.py @ 1baa392 lines 66-70.
    assert SYNTAX_UNITS_PATH == "/v1/syntax/units"
    assert MIB == 1024 * 1024
    assert PARSE_CAP_FILE_BYTES == 1 * MIB
    assert PARSE_CAP_REQUEST_BYTES == 8 * MIB
    assert PARSE_CAP_REQUEST_FILES == 200
    assert BODY_CAP_BYTES == 12 * MIB


def test_status_values() -> None:
    assert {s.value for s in FileStatus} == {"ok", "unparsed", "no_grammar"}


def test_request_shape_parses_both_anchor_forms() -> None:
    req = UnitsRequest.model_validate(
        {
            "repo": "o/r",
            "head_sha": "abc",
            "files": [
                {
                    "path": "a.py",
                    "blob_sha": "x",
                    "content": "a\n",
                    "anchors": [{"start": 1, "end": 1}, {"gap_after": 0}],
                }
            ],
        }
    )
    assert req.files[0].anchors == [SpanAnchor(start=1, end=1), GapAnchor(gap_after=0)]


def _file(**over: Any) -> dict[str, Any]:
    f: dict[str, Any] = {"path": "p", "blob_sha": "b", "content": "c", "anchors": []}
    f.update(over)
    return f


@pytest.mark.parametrize(
    "bad",
    [
        {"repo": "o/r", "head_sha": "a"},
        {"repo": "o/r", "head_sha": "a", "files": [], "extra": 1},
        {"repo": "o/r", "head_sha": "a", "files": [_file(anchors=[{"start": True, "end": 1}])]},
        {"repo": "o/r", "head_sha": "a", "files": [_file(anchors=[{"start": 1}])]},
        {"repo": "o/r", "head_sha": "a", "files": [_file(content=1)]},
    ],
    ids=["no-files", "extra-key", "bool-line", "half-span", "non-str-content"],
)
def test_request_not_in_contract_shape_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(pydantic.ValidationError):
        UnitsRequest.model_validate(bad)


def test_response_serializes_to_contract_keys() -> None:
    resp = UnitsResponse.model_validate(
        {
            "files": [
                {
                    "path": "a.py",
                    "blob_sha": "x",
                    "status": "ok",
                    "ranges": [{"start": 1, "end": 2, "heading": "class A"}],
                },
                {"path": "b.c", "blob_sha": "y", "status": "no_grammar"},
            ],
            "grammar_versions": {"python": "0.23.0"},
        }
    )
    dumped = resp.model_dump(mode="json")
    assert dumped["files"][0] == {
        "path": "a.py",
        "blob_sha": "x",
        "status": "ok",
        "ranges": [{"start": 1, "end": 2, "heading": "class A"}],
    }
    assert dumped["files"][1]["ranges"] == []
    assert dumped["grammar_versions"] == {"python": "0.23.0"}


@pytest.mark.parametrize(
    ("content", "n"),
    [
        ("", 0),
        ("a", 1),
        ("a\n", 1),
        ("a\nb", 2),
        ("a\r\nb\r\n", 2),
        ("a\x0bb c", 1),
    ],
)
def test_line_count_is_lf_only(content: str, n: int) -> None:
    assert line_count(content) == n


@pytest.mark.parametrize("content", ["", "hello\n", "日本語\n🙂", "a\r\nb"])
def test_git_blob_sha_matches_git(content: str) -> None:
    data = content.encode("utf-8")
    expected = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    assert git_blob_sha(content) == expected
    try:
        out = subprocess.run(
            ["git", "hash-object", "--stdin"], input=data, capture_output=True, check=True
        ).stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    assert git_blob_sha(content) == out


def test_anchor_in_range() -> None:
    n = 3
    assert anchor_in_range(SpanAnchor(start=1, end=3), n)
    assert not anchor_in_range(SpanAnchor(start=0, end=1), n)
    assert not anchor_in_range(SpanAnchor(start=2, end=1), n)
    assert not anchor_in_range(SpanAnchor(start=3, end=4), n)
    assert anchor_in_range(GapAnchor(gap_after=0), n)
    assert anchor_in_range(GapAnchor(gap_after=3), n)
    assert not anchor_in_range(GapAnchor(gap_after=4), n)
    assert not anchor_in_range(GapAnchor(gap_after=-1), n)
