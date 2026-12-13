"""Relay history -> prompt (S0 stage 1, check 4): schema before redaction,
redaction of the whole history before anything reaches codex, and nothing
built when redaction fails."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from lexora.backends.codex_tool_relay import ToolEnvelopeInvalid, build_relay_prompt
from lexora.ingress.gate import RedactionFailed

SECRET = "sk-ant-api03-1234567890abcdefghij"
NONCE = "n0nce"
TID = "toolu_lx_abc"
TOOLS = [{"name": n, "input_schema": {"type": "object"}} for n in ("read_file", "grep", "list")]


def _req(*, path: str = "src/a.py", result: Any = "line1", tools: Any = TOOLS, extra_input: dict[str, Any] | None = None) -> dict[str, Any]:
    tool_input: dict[str, Any] = {"path": path, **(extra_input or {})}
    return {
        "tools": tools,
        "messages": [
            {"role": "system", "content": "review this"},
            {"role": "user", "content": [{"type": "text", "text": "PR diff"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": TID, "name": "read_file", "input": tool_input}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": TID, "content": result}]},
        ],
    }


def test_secret_in_tool_result_is_redacted_before_codex() -> None:
    prompt = build_relay_prompt(_req(result=f"API_KEY={SECRET}\nok"), NONCE, TID)
    assert SECRET not in prompt
    assert "[tool_result]\nAPI_KEY=[REDACTED:" in prompt


def test_secret_in_tool_result_block_list_is_redacted() -> None:
    prompt = build_relay_prompt(_req(result=[{"type": "text", "text": SECRET}]), NONCE, TID)
    assert SECRET not in prompt


def test_secret_in_tool_use_input_value_is_redacted() -> None:
    prompt = build_relay_prompt(_req(path=f"cfg/{SECRET}"), NONCE, TID)
    assert SECRET not in prompt


def test_secret_in_message_text_is_redacted() -> None:
    req = _req()
    req["messages"][1]["content"][0]["text"] = f"token {SECRET}"
    assert SECRET not in build_relay_prompt(req, NONCE, TID)


def test_secret_as_tool_use_input_key_is_refused_not_sent() -> None:
    with pytest.raises(ToolEnvelopeInvalid) as exc:
        build_relay_prompt(_req(extra_input={SECRET: "x"}), NONCE, TID)
    assert SECRET not in str(exc.value)


def test_redactor_fault_sends_nothing() -> None:
    def boom(_: dict[str, Any]) -> None:
        raise RuntimeError("scanner crashed")

    with pytest.raises(RedactionFailed):
        build_relay_prompt(_req(result=SECRET), NONCE, TID, redact=boom)


def test_request_is_not_modified() -> None:
    req = _req(result=SECRET)
    before = copy.deepcopy(req)
    build_relay_prompt(req, NONCE, TID)
    assert req == before


def test_prompt_carries_instructions_and_nonce() -> None:
    prompt = build_relay_prompt(_req(), NONCE, TID)
    assert prompt.startswith("[system]\n") and NONCE in prompt


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.__setitem__("tools", [{"name": "write_file"}]),
        lambda r: r.__setitem__("tools", {"name": "read_file"}),
        lambda r: r.__setitem__("tool_choice", {"type": "any"}),
        lambda r: r.__setitem__("functions", [{"name": "f"}]),
        lambda r: r["messages"][2]["content"][0].__setitem__("name", "shell"),
        lambda r: r["messages"][2].__setitem__("role", "user"),
        lambda r: r["messages"][3]["content"][0].__setitem__("tool_use_id", "toolu_other"),
        lambda r: r["messages"].append({"role": "tool", "content": "x", "tool_call_id": "c"}),
        lambda r: r["messages"][1]["content"].append({"type": "image", "source": {}}),
        lambda r: r.__setitem__("messages", []),
    ],
)
def test_contract_violations_refused(mutate: Any) -> None:
    req = _req()
    mutate(req)
    with pytest.raises(ToolEnvelopeInvalid):
        build_relay_prompt(req, NONCE, TID)


def test_openai_tool_definition_shape_accepted() -> None:
    tools = [{"type": "function", "function": {"name": "grep", "parameters": {}}}]
    assert build_relay_prompt(_req(tools=tools), NONCE, TID)
