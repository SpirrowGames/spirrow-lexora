"""OpenAI tool_calls -> Anthropic tool_use blocks (S0 tool relay)."""

from __future__ import annotations

import json

import pytest

from lexora.api.anthropic_compat import openai_to_anthropic_response


def _resp(message: dict, finish: str = "tool_calls") -> dict:
    return {"id": "x", "choices": [{"message": message, "finish_reason": finish}], "usage": {}}


def test_tool_call_becomes_tool_use_block() -> None:
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "toolu_lx_1", "type": "function", "function": {"name": "grep", "arguments": json.dumps({"pattern": "TODO"})}}],
    }
    out = openai_to_anthropic_response(_resp(msg), "naysayer")
    assert out["stop_reason"] == "tool_use"
    assert out["content"] == [{"type": "tool_use", "id": "toolu_lx_1", "name": "grep", "input": {"pattern": "TODO"}}]


def test_text_answer_unchanged() -> None:
    out = openai_to_anthropic_response(_resp({"role": "assistant", "content": "hi"}, "stop"), "m")
    assert out["content"] == [{"type": "text", "text": "hi"}] and out["stop_reason"] == "end_turn"


def test_empty_text_answer_unchanged() -> None:
    out = openai_to_anthropic_response(_resp({"role": "assistant", "content": None}, "stop"), "m")
    assert out["content"] == [{"type": "text", "text": ""}]


@pytest.mark.parametrize("arguments", ["[1]", [], False, 0, "", "  ", "not json", "null", "0", ["a"], 1.5])
def test_non_object_arguments_raise(arguments: object) -> None:
    # Supplied values are never truthiness-substituted (PR-gate lexora#135
    # round 1, obj 3): falsy non-objects and the empty string raise too.
    msg = {"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "list", "arguments": arguments}}]}
    with pytest.raises(ValueError):
        openai_to_anthropic_response(_resp(msg), "m")


@pytest.mark.parametrize("function", [{"name": "list"}, {"name": "list", "arguments": None}])
def test_absent_arguments_mean_empty_object(function: dict) -> None:
    msg = {"role": "assistant", "tool_calls": [{"id": "t", "function": function}]}
    out = openai_to_anthropic_response(_resp(msg), "m")
    assert [b for b in out["content"] if b["type"] == "tool_use"][0]["input"] == {}


@pytest.mark.parametrize("arguments", ["{}", {}, '{"path": "a"}', {"path": "a"}])
def test_object_arguments_accepted(arguments: object) -> None:
    msg = {"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "list", "arguments": arguments}}]}
    out = openai_to_anthropic_response(_resp(msg), "m")
    block = [b for b in out["content"] if b["type"] == "tool_use"][0]
    assert block["input"] == (json.loads(arguments) if isinstance(arguments, str) else arguments)
