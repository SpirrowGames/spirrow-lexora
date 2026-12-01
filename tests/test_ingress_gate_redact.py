"""``redact_request`` on tool calls and non-text blocks (PR-gate on #96)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from lexora.ingress.gate import (
    DefinitionRedacted,
    KeyCollision,
    RedactionFailed,
    TierIngress,
    apply_ingress,
    redact_request,
)
from lexora.ingress.redact import Redactor, is_key_name

PREFIXED = "sk-ant-api03-1234567890abcdefghij"
PLAIN = "correcthorsebattery"


def _assert_gone(request: dict[str, Any], *secrets: str) -> None:
    text = json.dumps(request, ensure_ascii=False)
    for secret in secrets:
        assert secret not in text, secret


class TestOpenAIToolCalls:
    def _request(self, arguments: str) -> dict[str, Any]:
        return {
            "model": "naysayer",
            "messages": [
                {"role": "user", "content": "log in"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "login_service", "arguments": arguments},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
        }

    def test_gate_example_prefixed_key(self) -> None:
        request = self._request(json.dumps({"password": PREFIXED}))
        counts = redact_request(request)
        _assert_gone(request, PREFIXED)
        assert counts

    def test_plain_password_under_a_key_name(self) -> None:
        request = self._request(json.dumps({"user": "bob", "password": PLAIN}))
        redact_request(request)
        _assert_gone(request, PLAIN)
        call = request["messages"][1]["tool_calls"][0]
        args = json.loads(call["function"]["arguments"])  # still valid JSON
        assert args["user"] == "bob"
        assert args["password"].startswith("[REDACTED:assignment#")
        # Structural fields a later message must match are untouched.
        assert call["id"] == "call_1" and call["function"]["name"] == "login_service"
        assert request["messages"][2]["tool_call_id"] == "call_1"

    def test_nested_value_under_a_key_name(self) -> None:
        request = self._request(json.dumps({"auth": {"api_key": {"primary": PLAIN, "n": [PLAIN]}}}))
        redact_request(request)
        _assert_gone(request, PLAIN)

    def test_invalid_json_arguments_are_redacted_as_text(self) -> None:
        request = self._request('{"password": "' + PLAIN + '"')  # truncated JSON
        redact_request(request)
        _assert_gone(request, PLAIN)

    def test_legacy_function_call(self) -> None:
        request = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "f", "arguments": json.dumps({"x": PREFIXED})},
                }
            ]
        }
        redact_request(request)
        _assert_gone(request, PREFIXED)
        assert request["messages"][0]["function_call"]["name"] == "f"

    def test_other_message_text_fields(self) -> None:
        request = {"messages": [{"role": "assistant", "content": "", "reasoning_content": f"key {PREFIXED}"}]}
        redact_request(request)
        _assert_gone(request, PREFIXED)


class TestAnthropicBlocks:
    def test_tool_use_input(self) -> None:
        request = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "calling"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "login_service",
                            "input": {"password": PLAIN, "note": f"use {PREFIXED}", "id": PREFIXED},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": f"t {PREFIXED}"}],
                },
            ]
        }
        redact_request(request)
        _assert_gone(request, PLAIN, PREFIXED)
        block = request["messages"][0]["content"][1]
        assert (block["type"], block["id"], block["name"]) == ("tool_use", "toolu_1", "login_service")
        assert request["messages"][1]["content"][0]["tool_use_id"] == "toolu_1"

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "thinking", "thinking": f"the key is {PREFIXED}", "signature": "sig"},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": f"k={PREFIXED}"}},
            {"type": "some_future_block", "payload": {"deep": [f"x {PREFIXED}"]}},
        ],
        ids=["thinking", "text-document", "unknown-type"],
    )
    def test_non_text_blocks_fail_closed(self, block: dict[str, Any]) -> None:
        request = {"messages": [{"role": "assistant", "content": [block]}]}
        redact_request(request)
        _assert_gone(request, PREFIXED)
        assert request["messages"][0]["content"][0]["type"] == block["type"]

    def test_binary_media_is_passed_through(self) -> None:
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD" * 20}}
        request = {"messages": [{"role": "user", "content": [image]}]}
        assert not redact_request(request)
        assert request["messages"][0]["content"][0] == image


class TestNothingToRedact:
    def test_tool_call_without_secrets_is_unchanged(self) -> None:
        arguments = '{"path":"src/app.py",  "max_tokens":1024}'  # odd spacing kept verbatim
        request = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": arguments}}],
                }
            ]
        }
        before = json.dumps(request)
        assert not redact_request(request)
        assert json.loads(request["messages"][0]["tool_calls"][0]["function"]["arguments"]) == json.loads(arguments)
        assert json.dumps(request) == before


# ---------------------------------------------------------------------------
# T-ingress-json-keys-not-redacted (Bohr msg-1184 / msg-1186 / msg-1188 §A /
# msg-1190; cleared by Einstein). S = PREFIXED, P = PLAIN, K = a D-1 key
# name, N = an ordinary name.
# ---------------------------------------------------------------------------

K = "password"
N = "note"
N2 = "count"


def _label(secret: str) -> str:
    """The label a fresh request's first redaction of ``secret`` gets."""
    return Redactor().redact(secret)


def _tool_use(payload: Any) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "login_service", "input": payload}],
            }
        ]
    }


def _input(request: dict[str, Any]) -> Any:
    return request["messages"][0]["content"][0]["input"]


def _arguments_request(arguments: str) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}],
            }
        ]
    }


class TestJsonKeys:
    def test_d1_value_is_judged_on_the_original_key(self) -> None:
        """§A-1: the value under K is redacted as on develop (measured at
        df98600 on 2026-11-30 with this same input: same output, same
        counts)."""
        request = _tool_use({K: PLAIN})
        counts = redact_request(request)
        assert _input(request) == {K: "[REDACTED:assignment#1]"}
        assert dict(counts) == {"assignment": 1}

    def test_d1_nested_value_is_judged_on_the_original_key(self) -> None:
        """§A-2: under K, 8+ characters as serialized are redacted, shorter
        ones kept; the nested keys N and N2 are unchanged (develop df98600
        gives the same, measured 2026-11-30)."""
        request = _tool_use({K: {N: "abc", N2: 12345678}})
        counts = redact_request(request)
        assert _input(request) == {K: {N: "abc", N2: "[REDACTED:assignment#1]"}}
        assert dict(counts) == {"assignment": 1}

    def test_secret_in_a_key_and_a_text_share_one_label(self) -> None:
        """§A-3."""
        label = _label(PREFIXED)
        kind = label[len("[REDACTED:") :].split("#")[0]
        request = _tool_use({PREFIXED: N})
        request["messages"].append({"role": "user", "content": [{"type": "text", "text": "x " + PREFIXED}]})
        counts = redact_request(request)
        _assert_gone(request, PREFIXED)
        assert _input(request) == {label: N}
        assert request["messages"][1]["content"][0]["text"] == "x " + label
        assert counts[kind] == 2
        assert f"[REDACTED:{kind}#2]" not in json.dumps(request)

    def test_key_holding_a_key_name_and_a_secret(self) -> None:
        """§A-4: the key is rewritten; the value follows ``is_key_name`` of
        the key as sent."""
        key = K + "=" + PREFIXED
        request = _tool_use({key: PLAIN})
        redact_request(request)
        _assert_gone(request, PREFIXED)
        [(new_key, value)] = _input(request).items()
        assert new_key != key and "[REDACTED:" in new_key
        if is_key_name(key):
            assert value.startswith("[REDACTED:assignment#")
        else:
            assert value == PLAIN

    def test_key_collision_raises(self) -> None:
        """§A-5: a rewritten key equal to another key of the object, in
        either order."""
        label = _label(PREFIXED)
        for payload in ({PREFIXED: N, label: N}, {label: N, PREFIXED: N}):
            with pytest.raises(KeyCollision):
                redact_request(_tool_use(payload))

    def test_key_collision_fails_the_gate(self) -> None:
        router = MagicMock()
        router.tier_ingress = MagicMock(return_value=TierIngress(redact=True, codex_chain=False, unrouted=None))
        request = _tool_use({PREFIXED: N, _label(PREFIXED): N})
        with pytest.raises(RedactionFailed):
            apply_ingress(router, "tier", None, request, MagicMock())

    def test_arguments_with_only_a_key_hit_are_reserialized(self) -> None:
        """§A-6."""
        arguments = json.dumps({PREFIXED: N})
        request = _arguments_request(arguments)
        assert redact_request(request)
        sent = request["messages"][0]["tool_calls"][0]["function"]["arguments"]
        assert sent != arguments
        assert json.loads(sent) == {_label(PREFIXED): N}

    def test_nested_keys_are_rewritten_and_structural_keys_only_skipped_at_top(self) -> None:
        request = _tool_use({"a": [{PREFIXED: 1}], "b": {"id": {PREFIXED: 2}}})
        redact_request(request)
        _assert_gone(request, PREFIXED)
        block = request["messages"][0]["content"][0]
        assert (block["type"], block["id"], block["name"]) == ("tool_use", "toolu_1", "login_service")

    def test_nothing_to_redact_keeps_keys_and_bytes(self) -> None:
        """§A-7."""
        request = _tool_use({N: PLAIN, N2: {N: [PLAIN]}})
        arguments = '{"note":  "' + PLAIN + '"}'
        request["messages"].append(_arguments_request(arguments)["messages"][0])
        before = json.dumps(request)
        assert not redact_request(request)
        assert json.dumps(request) == before
        assert request["messages"][1]["tool_calls"][0]["function"]["arguments"] == arguments


def _definition(
    form: str, *, description: str, prop: str, prop_description: str, enum: list[str] | None = None
) -> tuple[str, dict[str, Any]]:
    """(request field, one definition) in Anthropic, OpenAI ``tools[].function``
    or legacy top-level ``functions`` form (msg-1188 §B (a)/(b)/(c))."""
    spec: dict[str, Any] = {"type": "string", "description": prop_description}
    if enum is not None:
        spec["enum"] = enum
    schema = {"type": "object", "properties": {prop: spec}, "required": [prop]}
    if form == "anthropic":
        return "tools", {"name": "login_service", "description": description, "input_schema": schema}
    if form == "openai":
        return "tools", {
            "type": "function",
            "function": {"name": "login_service", "description": description, "parameters": schema},
        }
    return "functions", {"name": "login_service", "description": description, "parameters": schema}


DEFINITION_FORMS = ["anthropic", "openai", "openai-functions"]
LONG_DESCRIPTION = "The value for this field, for example " + PLAIN + ", is free text used by tools."
#: Where S goes in a definition (msg-1188 §B-1, msg-1190 test 2).
DEFINITION_HITS: dict[str, dict[str, Any]] = {
    "description": {"description": "log in with " + PREFIXED, "prop": N, "prop_description": LONG_DESCRIPTION},
    "property-key": {"description": "log in", "prop": PREFIXED, "prop_description": LONG_DESCRIPTION},
    "enum-value": {
        "description": "log in",
        "prop": N,
        "prop_description": LONG_DESCRIPTION,
        "enum": ["a", PREFIXED],
    },
    "under-key-name-property": {"description": "log in", "prop": K, "prop_description": "use " + PREFIXED},
}


class TestToolDefinitions:
    @pytest.mark.parametrize("form", DEFINITION_FORMS)
    @pytest.mark.parametrize("where", list(DEFINITION_HITS))
    def test_a_hit_anywhere_stops(self, form: str, where: str) -> None:
        field, definition = _definition(form, **DEFINITION_HITS[where])
        request = {"messages": [{"role": "user", "content": "hi"}], field: [definition]}
        with pytest.raises(DefinitionRedacted) as info:
            redact_request(request)
        assert PREFIXED not in str(info.value)

    @pytest.mark.parametrize("form", DEFINITION_FORMS)
    def test_clean_definitions_pass_unchanged(self, form: str) -> None:
        """msg-1190 test 1: a property named K with a long, ordinary
        description passes: no D-1 forcing inside definitions."""
        field, definition = _definition(form, description="log in", prop=K, prop_description=LONG_DESCRIPTION)
        request = {"messages": [{"role": "user", "content": "hi"}], field: [definition]}
        before = json.dumps(request)
        assert not redact_request(request)
        assert json.dumps(request) == before

    def test_dict_of_no_known_form_is_scanned(self) -> None:
        """msg-1190 test 3."""
        assert not redact_request({"tools": [{"foo": N}]})
        with pytest.raises(DefinitionRedacted):
            redact_request({"tools": [{"foo": PREFIXED}]})

    def test_null_definitions_are_left_as_sent(self) -> None:
        """PR-gate on #123: ``null`` is not a shape error."""
        request = {"messages": [{"role": "user", "content": "hi"}], "tools": None, "functions": None}
        assert not redact_request(request)
        assert request["tools"] is None and request["functions"] is None

    @pytest.mark.parametrize(
        "request_",
        [{"tools": {"name": "x"}}, {"functions": "x"}, {"tools": ["x"]}, {"functions": [{"name": "x"}, 3]}],
        ids=["tools-dict", "functions-str", "tools-str-element", "functions-int-element"],
    )
    def test_not_a_list_of_objects_stops(self, request_: dict[str, Any]) -> None:
        with pytest.raises(DefinitionRedacted):
            redact_request(request_)
