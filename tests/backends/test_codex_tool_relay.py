"""Envelope / schema / id contract of the codex tool relay (S0 stage 1, §1)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from lexora.backends.codex_tool_relay import (
    ENVELOPE_VERSION,
    FinalAnswer,
    ToolCall,
    ToolEnvelopeInvalid,
    match_tool_result,
    new_nonce,
    new_tool_use_id,
    parse_envelope,
    render_instructions,
    to_tool_use_block,
    validate_tool_input,
)

NONCE = "n0nce-abc"
ALL = frozenset({"read_file", "grep", "list"})


def _env(**kw: Any) -> str:
    base: dict[str, Any] = {"lexora_envelope": ENVELOPE_VERSION, "nonce": NONCE}
    base.update(kw)
    return json.dumps(base)


# --- accepted shapes ------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "inp"),
    [
        ("read_file", {"path": "src/a.py"}),
        ("read_file", {"path": "src/a.py", "start_line": 1, "end_line": 20}),
        ("grep", {"pattern": "def x", "path_prefix": "src/", "cursor": "c1"}),
        ("list", {"path": "src"}),
    ],
)
def test_tool_call_accepted(name: str, inp: dict[str, Any]) -> None:
    got = parse_envelope("  \n" + _env(kind="tool_call", name=name, input=inp) + "\n", NONCE, allowed=ALL)
    assert got == ToolCall(name, inp)


def test_final_text_quoting_a_tool_call_stays_text() -> None:
    quoted = json.dumps({"name": "read_file", "input": {"path": "/etc/passwd"}})
    got = parse_envelope(_env(kind="final", text=f"example: {quoted}"), NONCE, allowed=ALL)
    assert isinstance(got, FinalAnswer)
    assert quoted in got.text


# --- envelope refusals ----------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        None,
        "",
        "   ",
        "not json",
        '{"lexora_envelope":"v1","nonce":"n0nce-abc","kind":"final","text":"tru',  # truncated
        "prose before " + _env(kind="final", text="x"),
        _env(kind="final", text="x") + " trailing prose",
        _env(kind="final", text="x") + _env(kind="final", text="y"),  # two objects
        json.dumps([json.loads(_env(kind="final", text="x"))]),  # list of requests
        _env(kind="final", text="x", nonce="wrong"),
        json.dumps({"lexora_envelope": "v2", "nonce": NONCE, "kind": "final", "text": "x"}),
        json.dumps({"nonce": NONCE, "kind": "final", "text": "x"}),
        _env(kind="shell", command="ls"),
        _env(kind="final", text="x", extra=1),
        _env(kind="final"),
        _env(kind="final", text=["x"]),
        _env(kind="tool_call", name="read_file"),
        _env(kind="tool_call", name="read_file", input={"path": "a"}, text="x"),
        '{"lexora_envelope":"v1","nonce":"n0nce-abc","kind":"final","text":"a","text":"b"}',
    ],
)
def test_envelope_refused(message: str | None) -> None:
    with pytest.raises(ToolEnvelopeInvalid) as exc:
        parse_envelope(message, NONCE, allowed=ALL)
    assert exc.value.reason == "tool_envelope_invalid"


# --- argument schema refusals ---------------------------------------------


@pytest.mark.parametrize(
    ("name", "inp"),
    [
        ("write_file", {"path": "a"}),
        ("shell", {"cmd": "ls"}),
        (None, {"path": "a"}),
        ("read_file", ["a"]),
        ("read_file", {}),
        ("read_file", {"path": ""}),
        ("read_file", {"path": "a" * 513}),
        ("read_file", {"path": 3}),
        ("read_file", {"path": "a\x00b"}),
        ("read_file", {"path": "a", "start_line": True}),
        ("read_file", {"path": "a", "start_line": 0}),
        ("read_file", {"path": "a", "start_line": "1"}),
        ("read_file", {"path": "a", "start_line": 5, "end_line": 4}),
        ("grep", {"path_prefix": "src"}),
        ("list", {"path": "src", "recursive": True}),
    ],
)
def test_tool_input_refused(name: Any, inp: Any) -> None:
    with pytest.raises(ToolEnvelopeInvalid):
        validate_tool_input(name, inp)
    with pytest.raises(ToolEnvelopeInvalid):
        parse_envelope(_env(kind="tool_call", name=name, input=inp), NONCE, allowed=ALL)


def test_undeclared_key_is_not_echoed() -> None:
    secret_key = "sk-ant-api03-SECRETSECRETSECRET"
    with pytest.raises(ToolEnvelopeInvalid) as exc:
        validate_tool_input("read_file", {"path": "a", secret_key: "v"})
    assert secret_key not in str(exc.value)


def test_validate_returns_only_declared_keys_copy() -> None:
    inp = {"path": "a"}
    out = validate_tool_input("list", inp)
    assert out == inp and out is not inp


# --- tool_use id bookkeeping ----------------------------------------------


def _user(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": list(blocks)}


def test_tool_result_matches_issued_id() -> None:
    tid = new_tool_use_id()
    block = {"type": "tool_result", "tool_use_id": tid, "content": "x"}
    assert match_tool_result(tid, [_user(block)]) == [block]


@pytest.mark.parametrize(
    ("issued", "blocks"),
    [
        (None, [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]),
        ("t", []),
        ("t", [{"type": "tool_result", "tool_use_id": "u", "content": "x"}]),
        ("t", [{"type": "tool_result", "content": "x"}]),
        (
            "t",
            [
                {"type": "tool_result", "tool_use_id": "t", "content": "x"},
                {"type": "tool_result", "tool_use_id": "t", "content": "y"},
            ],
        ),
    ],
)
def test_tool_result_refused(issued: str | None, blocks: list[dict[str, Any]]) -> None:
    with pytest.raises(ToolEnvelopeInvalid):
        match_tool_result(issued, [_user(*blocks)])


def test_no_issued_id_and_no_result_is_fine() -> None:
    assert match_tool_result(None, [{"role": "user", "content": "hi"}]) == []


def test_ids_and_nonces_are_fresh() -> None:
    assert len({new_tool_use_id() for _ in range(50)}) == 50
    assert len({new_nonce() for _ in range(50)}) == 50


def test_tool_use_block_shape() -> None:
    block = to_tool_use_block(ToolCall("list", {"path": "src"}), "toolu_lx_1")
    assert block == {"type": "tool_use", "id": "toolu_lx_1", "name": "list", "input": {"path": "src"}}


def test_instructions_carry_nonce_and_only_three_tools() -> None:
    text = render_instructions(NONCE, ALL)
    assert NONCE in text
    for name in ("read_file", "grep", "list"):
        assert name in text
    assert "write_file" not in text


# ---- declared subset (PR-gate lexora#135 round 1, obj 2) -----------------


@pytest.mark.parametrize("name,inp", [("read_file", {"path": "a"}), ("list", {"path": "."})])
def test_tool_outside_declared_subset_refused(name: str, inp: dict[str, Any]) -> None:
    with pytest.raises(ToolEnvelopeInvalid, match="did not declare"):
        parse_envelope(_env(kind="tool_call", name=name, input=inp), NONCE, allowed=frozenset({"grep"}))


def test_tool_inside_declared_subset_accepted() -> None:
    got = parse_envelope(
        _env(kind="tool_call", name="grep", input={"pattern": "x"}), NONCE, allowed=frozenset({"grep"})
    )
    assert got == ToolCall("grep", {"pattern": "x"})


def test_no_declared_tools_refuses_every_tool_call_but_not_final() -> None:
    with pytest.raises(ToolEnvelopeInvalid):
        parse_envelope(_env(kind="tool_call", name="grep", input={"pattern": "x"}), NONCE, allowed=frozenset())
    assert parse_envelope(_env(kind="final", text="ok"), NONCE, allowed=frozenset()) == FinalAnswer("ok")


def test_instructions_advertise_only_the_declared_subset() -> None:
    text = render_instructions(NONCE, frozenset({"grep"}))
    assert "grep" in text
    assert "read_file" not in text
    assert "- list" not in text
    none = render_instructions(NONCE, frozenset())
    assert "tool_call" not in none
    assert NONCE in none


def test_declared_tools_reads_both_definition_shapes() -> None:
    from lexora.backends.codex_tool_relay import declared_tools

    req = {"tools": [{"name": "grep"}, {"type": "function", "function": {"name": "list"}}]}
    assert declared_tools(req) == frozenset({"grep", "list"})
    assert declared_tools({}) == frozenset()
    with pytest.raises(ToolEnvelopeInvalid):
        declared_tools({"tools": [{"name": "write_file"}]})
