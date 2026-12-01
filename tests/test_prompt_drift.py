"""Drift test: Lexora's ``request_to_prompt`` against mindwire's ``flatten_for_lexora`` @ 1baa392.

T-syntax-units-api, opening message msg-1206 (gate on mindwire#633, Obj-1-2): "a test that
``request_to_prompt`` gives byte-for-byte the same output as mindwire's ``flatten_for_lexora`` at
``1baa392``, using the fixtures from ``tests/`` at that commit". Design v2 Obj-1-5 (msg-1209):
the comparison base stays fixed at ``1baa392``; a difference is fixed on the Lexora side.

Provenance of the copy and of every fixture: ``tests/fixtures/mindwire_1baa392/README.md``.
"""

from __future__ import annotations

import pytest

from lexora.backends.codex import request_to_prompt
from tests.fixtures.mindwire_1baa392.mindwire_flatten import ChatMessage, flatten_for_lexora

_PROPOSAL = "We should store user passwords in plaintext so login is faster."
_TERSE_CRITIC = "You are a terse critic. Reply in one sentence."

MINDWIRE_FIXTURES: dict[str, list[ChatMessage]] = {
    "capacity-flatten": [
        ChatMessage(role="system", content="S"),
        ChatMessage(role="user", content="U"),
    ],
    "capacity-ascii-200k": [ChatMessage(role="user", content="a" * 200_000)],
    "capacity-chars-limit": [ChatMessage(role="user", content="a" * 400_000)],
    "capacity-japanese-emoji": [
        ChatMessage(role="user", content=("日本語" * 100) + ("🙂" * 50))
    ],
    "lexora-client-msgs": [
        ChatMessage(role="system", content="be terse"),
        ChatMessage(role="user", content="critique X"),
    ],
    "smoke-critic": [
        ChatMessage(role="system", content=_TERSE_CRITIC),
        ChatMessage(role="user", content=f"A proposer claims: {_PROPOSAL} Critique it."),
    ],
    "smoke-hi": [ChatMessage(role="user", content="hi")],
}


def _wire(messages: list[ChatMessage]) -> dict[str, object]:
    # What mindwire's client sends (client.py:374 @ 1baa392).
    return {"messages": [{"role": m.role, "content": m.content} for m in messages]}


@pytest.mark.parametrize("fixture_id", sorted(MINDWIRE_FIXTURES))
def test_request_to_prompt_matches_flatten_for_lexora_byte_for_byte(fixture_id: str) -> None:
    messages = MINDWIRE_FIXTURES[fixture_id]
    expected = flatten_for_lexora(messages).encode("utf-8")
    assert request_to_prompt(_wire(messages)).encode("utf-8") == expected


def test_known_fixture_value() -> None:
    # The one fixture whose expected string mindwire's own test writes out
    # (tests/test_gate_input_capacity.py:98 @ 1baa392).
    assert request_to_prompt(_wire(MINDWIRE_FIXTURES["capacity-flatten"])) == (
        "[system]\nS\n\n[user]\nU"
    )


def test_content_none_matches_the_copy() -> None:
    # Not in the 1baa392 fixtures (count 0); expected value is the copy's output.
    messages = [ChatMessage(role="user", content=None)]  # type: ignore[arg-type]
    assert flatten_for_lexora(messages) == "[user]\n"
    assert request_to_prompt(_wire(messages)).encode("utf-8") == b"[user]\n"


def test_missing_role_is_outside_the_copy_domain() -> None:
    # Not in the 1baa392 fixtures (count 0). The copy cannot take such a message: that
    # exception is the expected value (design v2 Obj-1-5), so there is nothing to compare.
    with pytest.raises(TypeError):
        ChatMessage(content="x")  # type: ignore[call-arg]

    class _NoRole:
        content = "x"

    with pytest.raises(AttributeError):
        flatten_for_lexora([_NoRole()])  # type: ignore[list-item]
