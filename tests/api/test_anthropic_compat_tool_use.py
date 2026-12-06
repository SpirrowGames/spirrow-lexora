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


def test_non_object_arguments_raise() -> None:
    msg = {"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "list", "arguments": "[1]"}}]}
    with pytest.raises(ValueError):
        openai_to_anthropic_response(_resp(msg), "m")
