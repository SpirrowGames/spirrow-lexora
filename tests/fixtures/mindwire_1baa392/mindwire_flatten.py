"""Verbatim copies from spirrow-mindwire at commit 1baa392 (see README.md for blob shas).

Only the two definitions are copied; the surrounding imports are the minimum they need. Do not
edit the copied bodies: the drift test compares Lexora against exactly this text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


# --- src/spirrow_mindwire/lexora/client.py @ 1baa392, lines 141-146 (verbatim) ---
@dataclass(frozen=True)
class ChatMessage:
    """One OpenAI-style chat message (``role`` + ``content``)."""

    role: str  # "system" / "user" / "assistant"
    content: str


# --- src/spirrow_mindwire/naysayer/gate_input/capacity.py @ 1baa392, lines 114-121 (verbatim) ---
def flatten_for_lexora(messages: Sequence[ChatMessage]) -> str:
    """The single prompt Lexora's ``request_to_prompt`` builds from ``messages``.

    Each message becomes ``[role]\\n<text>`` and they are joined by blank lines (read in
    spirrow-lexora ``codex.py`` at ``3e19e90``, recorded in the PR-0 measurement doc §2(a)). The
    capacity check measures this string, because it is what reaches codex.
    """
    return "\n\n".join(f"[{m.role}]\n{m.content or ''}" for m in messages)
