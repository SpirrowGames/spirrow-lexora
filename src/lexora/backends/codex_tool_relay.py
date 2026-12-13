"""Text-relayed tool round-trip contract for the codex naysayer (S0 stage 1).

T-naysayer-tool-roundtrip-s0, design v2 §1 (Bohr msg-1285, approved by
Einstein msg-1286 / msg-1288). ``codex exec`` cannot take caller-supplied
function tools, so Lexora relays three read-only tools (``read_file``,
``grep``, ``list``) through text: the model ends its turn with exactly one
JSON *envelope*, Lexora turns a ``tool_call`` envelope into an Anthropic
``tool_use`` block, and the MindWire driver executes it. Codex itself never
runs a tool, so ``classify_events`` stays as strict as before.

This module is the pure half of that contract: the argument schemas, the
envelope parser, and the ``tool_use`` id bookkeeping. It performs no I/O.
``CodexBackend`` calls it only when its ``tool_relay`` flag is set
(``CodexSettings.tool_relay``, default off; S0 stage 1, §3).

Every refusal here raises :class:`ToolEnvelopeInvalid` (reason
``tool_envelope_invalid``); nothing is converted or executed on a refusal.
The refusal cases are pinned in
``tests/backends/test_codex_tool_relay.py`` (one test per case).
"""

from __future__ import annotations

import hmac
import json
import secrets
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lexora.backends.base import BackendError

#: Envelope version tag. A different value is refused.
ENVELOPE_VERSION = "v1"

#: The reason string every refusal in this module carries.
REASON_ENVELOPE_INVALID = "tool_envelope_invalid"

#: The only tool names the relay knows (design v2 §1: "the fixed three" are
#: tool names). Anything else is refused before it leaves Lexora.
RELAY_TOOL_NAMES: tuple[str, ...] = ("read_file", "grep", "list")

#: Upper bounds on string arguments. Paths and cursors are short by nature;
#: a long value is far more likely to be smuggled content than a real path.
MAX_PATH_LEN = 512
MAX_PATTERN_LEN = 512
MAX_CURSOR_LEN = 256
#: Upper bound on the ``final`` text (an ObjectionReport is far smaller).
MAX_FINAL_TEXT_LEN = 200_000
#: Upper bound on a line number argument.
MAX_LINE = 10_000_000


@dataclass(frozen=True)
class _Field:
    kind: type
    required: bool
    max_len: int = 0


#: Per-tool argument schemas (``additionalProperties: false``). A key not
#: listed here is refused: this is what keeps a secret out of a *key* of
#: ``tool_use.input``, which the general redactor skips
#: (spirrow-lexora/T-ingress-json-keys-not-redacted; design v2 §2 check 4).
TOOL_SCHEMAS: dict[str, dict[str, _Field]] = {
    "read_file": {
        "path": _Field(str, True, MAX_PATH_LEN),
        "start_line": _Field(int, False),
        "end_line": _Field(int, False),
    },
    "grep": {
        "pattern": _Field(str, True, MAX_PATTERN_LEN),
        "path_prefix": _Field(str, False, MAX_PATH_LEN),
        "cursor": _Field(str, False, MAX_CURSOR_LEN),
    },
    "list": {
        "path": _Field(str, True, MAX_PATH_LEN),
        "cursor": _Field(str, False, MAX_CURSOR_LEN),
    },
}

_ENVELOPE_KEYS_TOOL_CALL = frozenset({"lexora_envelope", "nonce", "kind", "name", "input"})
_ENVELOPE_KEYS_FINAL = frozenset({"lexora_envelope", "nonce", "kind", "text"})


class ToolEnvelopeInvalid(BackendError):
    """The model's last message is not one valid envelope, or a tool
    argument / ``tool_result`` breaks the relay contract.

    Deliberately a plain ``BackendError``: it is not in the retry handler's
    retryable set, so a refused envelope is never retried against the
    subscription window. ``reason`` is always ``tool_envelope_invalid``;
    ``detail`` says which check failed (for logs and the notifier, never
    the offending content itself).
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"{REASON_ENVELOPE_INVALID}: {detail}")
        self.reason = REASON_ENVELOPE_INVALID
        self.detail = detail


@dataclass(frozen=True)
class ToolCall:
    """A validated ``tool_call`` envelope."""

    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class FinalAnswer:
    """A validated ``final`` envelope. ``text`` is opaque: a JSON object
    quoted inside it is just characters and is never parsed as a request."""

    text: str


def new_nonce() -> str:
    """A fresh per-request nonce (128 bits, URL-safe)."""
    return secrets.token_urlsafe(16)


def new_tool_use_id() -> str:
    """A ``tool_use.id`` minted by Lexora, never by the model."""
    return "toolu_lx_" + secrets.token_hex(12)


def validate_tool_input(name: Any, arguments: Any) -> dict[str, Any]:
    """Validate one tool name and its arguments against ``TOOL_SCHEMAS``.

    Returns a fresh dict holding only the declared keys. The MindWire driver
    re-runs the same check on its side (design v2 §1 "driver side").

    Raises ``ToolEnvelopeInvalid`` for an unknown tool name, a non-object
    argument set, an undeclared key, a missing required key, a wrong type, an
    over-long string, or an out-of-range line number.
    """
    if not isinstance(name, str) or name not in TOOL_SCHEMAS:
        raise ToolEnvelopeInvalid("unknown tool name")
    if not isinstance(arguments, dict):
        raise ToolEnvelopeInvalid(f"{name}: input must be an object")
    schema = TOOL_SCHEMAS[name]
    extra = [k for k in arguments if k not in schema]
    if extra:
        # The key itself is not echoed: it may be the secret.
        raise ToolEnvelopeInvalid(f"{name}: {len(extra)} undeclared input key(s)")
    out: dict[str, Any] = {}
    for key, spec in schema.items():
        if key not in arguments:
            if spec.required:
                raise ToolEnvelopeInvalid(f"{name}: missing required '{key}'")
            continue
        value = arguments[key]
        if spec.kind is int:
            # bool is an int subclass; refuse it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ToolEnvelopeInvalid(f"{name}: '{key}' must be an integer")
            if value < 1 or value > MAX_LINE:
                raise ToolEnvelopeInvalid(f"{name}: '{key}' out of range")
        else:
            if not isinstance(value, str):
                raise ToolEnvelopeInvalid(f"{name}: '{key}' must be a string")
            if not value or len(value) > spec.max_len:
                raise ToolEnvelopeInvalid(f"{name}: '{key}' empty or too long")
            if "\x00" in value:
                raise ToolEnvelopeInvalid(f"{name}: '{key}' contains NUL")
        out[key] = value
    if name == "read_file" and "start_line" in out and "end_line" in out:
        if out["end_line"] < out["start_line"]:
            raise ToolEnvelopeInvalid("read_file: end_line before start_line")
    return out


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ToolEnvelopeInvalid("duplicate key in envelope")
        seen[key] = value
    return seen


def parse_envelope(last_message: str | None, nonce: str, *, allowed: Collection[str]) -> ToolCall | FinalAnswer:
    """Parse the model's whole last message as exactly one envelope.

    The message, stripped of surrounding whitespace, must be one JSON object
    and nothing else -- no prose around it, no second object, no partial
    match. Refused (``ToolEnvelopeInvalid``): an empty message, a message
    that is not JSON or is truncated, a non-object (a list of requests
    included), a duplicate key, a wrong version, a nonce mismatch, an unknown
    ``kind``, an undeclared or missing envelope key, a tool name outside
    ``allowed`` (the tools THIS request declared, see ``declared_tools``),
    and any tool argument ``validate_tool_input`` refuses. ``allowed`` has
    no default, so no caller falls back to the global set by omission.
    """
    if last_message is None or not last_message.strip():
        raise ToolEnvelopeInvalid("empty last message")
    try:
        obj = json.loads(last_message.strip(), object_pairs_hook=_reject_duplicate_keys)
    except ToolEnvelopeInvalid:
        raise
    except ValueError as exc:
        raise ToolEnvelopeInvalid("last message is not exactly one JSON object") from exc
    if not isinstance(obj, dict):
        raise ToolEnvelopeInvalid("envelope must be a single JSON object")
    if obj.get("lexora_envelope") != ENVELOPE_VERSION:
        raise ToolEnvelopeInvalid("missing or unknown envelope version")
    got_nonce = obj.get("nonce")
    if not isinstance(got_nonce, str) or not hmac.compare_digest(
        got_nonce.encode("utf-8"), nonce.encode("utf-8")
    ):
        raise ToolEnvelopeInvalid("nonce mismatch")
    kind = obj.get("kind")
    if kind == "final":
        if set(obj) != _ENVELOPE_KEYS_FINAL:
            raise ToolEnvelopeInvalid("final envelope keys do not match the contract")
        text = obj["text"]
        if not isinstance(text, str) or len(text) > MAX_FINAL_TEXT_LEN:
            raise ToolEnvelopeInvalid("final text must be a bounded string")
        return FinalAnswer(text)
    if kind == "tool_call":
        if set(obj) != _ENVELOPE_KEYS_TOOL_CALL:
            raise ToolEnvelopeInvalid("tool_call envelope keys do not match the contract")
        if not isinstance(obj["name"], str) or obj["name"] not in allowed:
            raise ToolEnvelopeInvalid("tool_call names a tool this request did not declare")
        return ToolCall(obj["name"], validate_tool_input(obj["name"], obj["input"]))
    raise ToolEnvelopeInvalid("unknown envelope kind")


def match_tool_result(issued_id: str | None, messages: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The ``tool_result`` blocks of the last user message, checked against
    the one ``tool_use.id`` Lexora issued on the previous turn.

    Refused (``ToolEnvelopeInvalid``): a ``tool_result`` when no id was
    issued, more or fewer than exactly one ``tool_result``, or an id that is
    not the issued one. Returns the single matching block.
    """
    if not messages:
        raise ToolEnvelopeInvalid("no messages")
    last = messages[-1]
    content = last.get("content")
    blocks = [b for b in content if isinstance(b, Mapping) and b.get("type") == "tool_result"] if isinstance(content, list) else []
    if issued_id is None:
        if blocks:
            raise ToolEnvelopeInvalid("tool_result without an issued tool_use id")
        return []
    if len(blocks) != 1:
        raise ToolEnvelopeInvalid("expected exactly one tool_result")
    got = blocks[0].get("tool_use_id")
    if not isinstance(got, str) or not hmac.compare_digest(got.encode("utf-8"), issued_id.encode("utf-8")):
        raise ToolEnvelopeInvalid("tool_result id does not match the issued tool_use id")
    return [blocks[0]]


def to_tool_use_block(call: ToolCall, tool_use_id: str) -> dict[str, Any]:
    """The Anthropic ``tool_use`` content block for a validated call."""
    return {"type": "tool_use", "id": tool_use_id, "name": call.name, "input": dict(call.input)}


def render_instructions(nonce: str, allowed: Collection[str]) -> str:
    """The instruction text that tells the model the envelope contract.

    Only the relay tools in ``allowed`` (the request's declared subset, see
    ``declared_tools``) are described; with none, only the ``final`` form is
    offered. The nonce is given here and nowhere else.
    """
    framing = (
        "End EVERY turn with exactly one JSON object as your whole final message, "
        "with no text before or after it.\n"
    )
    final = (
        f'To give your answer: {{"lexora_envelope":"{ENVELOPE_VERSION}","nonce":"{nonce}",'
        '"kind":"final","text":"<your full answer>"}\n'
    )
    names = [name for name in TOOL_SCHEMAS if name in allowed]
    if not names:
        return "No tools are available on this turn.\n" + framing + final + "Do not call any tool."
    tools = "\n".join(
        f"- {name}: input keys "
        + ", ".join(f"{k}{'' if f.required else '?'} ({f.kind.__name__})" for k, f in TOOL_SCHEMAS[name].items())
        for name in names
    )
    return (
        f"You may read the repository under review through these read-only tools: {', '.join(names)}.\n"
        f"{tools}\n"
        + framing
        + f'To call one tool: {{"lexora_envelope":"{ENVELOPE_VERSION}","nonce":"{nonce}",'
        '"kind":"tool_call","name":"<tool>","input":{...}}\n'
        + final
        + "Request at most one tool per turn. Do not use any other tool."
    )


# --------------------------------------------------------------------------
# History -> prompt (check 4: redaction before anything reaches codex)
# --------------------------------------------------------------------------


def _definition_name(definition: Any) -> Any:
    if not isinstance(definition, Mapping):
        return None
    if isinstance(definition.get("function"), Mapping):  # OpenAI shape
        return definition["function"].get("name")
    return definition.get("name")  # Anthropic shape


def check_tool_definitions(request: Mapping[str, Any]) -> None:
    """``tools`` may name only the relay tools; ``functions`` /
    ``function_call`` are refused, and ``tool_choice`` is ignored by the
    relay and so refused rather than silently dropped."""
    for key in ("functions", "function_call", "tool_choice"):
        if request.get(key):
            raise ToolEnvelopeInvalid(f"'{key}' is not accepted on the relay path")
    tools = request.get("tools")
    if tools is None:
        return
    if not isinstance(tools, list):
        raise ToolEnvelopeInvalid("'tools' is not a list")
    for definition in tools:
        if _definition_name(definition) not in TOOL_SCHEMAS:
            raise ToolEnvelopeInvalid("'tools' names a tool outside the relay set")


def declared_tools(request: Mapping[str, Any]) -> frozenset[str]:
    """The relay tools THIS request declared in ``tools`` (checked by
    ``check_tool_definitions`` first). The prompt advertises only these and
    the backend passes them to ``parse_envelope`` as ``allowed``, so it never
    answers with a call the caller cannot execute."""
    check_tool_definitions(request)
    return frozenset(_definition_name(d) for d in request.get("tools") or [])


def _blocks(message: Mapping[str, Any]) -> list[Any]:
    content = message.get("content")
    return content if isinstance(content, list) else []


def check_history(messages: Sequence[Mapping[str, Any]]) -> None:
    """Every ``tool_use`` in the history must name a relay tool and carry
    schema-valid input; OpenAI ``tool_calls`` / ``tool`` role messages are
    refused (the relay speaks the Anthropic block shape only). Runs on the
    request as received, BEFORE redaction, so an undeclared key -- which
    may itself be a secret -- is refused rather than rewritten and sent."""
    for message in messages:
        if not isinstance(message, Mapping):
            raise ToolEnvelopeInvalid("each message must be an object")
        if message.get("role") == "tool" or message.get("tool_calls") or message.get("function_call"):
            raise ToolEnvelopeInvalid("OpenAI tool messages are not accepted on the relay path")
        for block in _blocks(message):
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                if message.get("role") != "assistant":
                    raise ToolEnvelopeInvalid("tool_use outside an assistant message")
                validate_tool_input(block.get("name"), block.get("input"))


def _render_block(block: Any) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, Mapping):
        raise ToolEnvelopeInvalid("unsupported content part")
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text", ""))
    if kind == "tool_use":
        return "[tool_call " + str(block.get("name")) + "] " + json.dumps(block.get("input"), ensure_ascii=False, sort_keys=True)
    if kind == "tool_result":
        content = block.get("content")
        if isinstance(content, list):
            text = "\n".join(_render_block(c) for c in content)
        else:
            text = "" if content is None else str(content)
        flag = " error" if block.get("is_error") else ""
        return f"[tool_result{flag}]\n{text}"
    raise ToolEnvelopeInvalid(f"unsupported content block '{kind}'")


def build_relay_prompt(
    request: Mapping[str, Any],
    nonce: str,
    issued_id: str | None,
    *,
    redact: Any = None,
) -> str:
    """The stdin prompt for one relay turn, built from a REDACTED copy.

    Order: tool definitions, history schema and the ``tool_result`` id are
    checked on the request as received (``ToolEnvelopeInvalid``); then a deep
    copy is redacted with the ingress redactor (message text, ``tool_use``
    input keys and values, ``tool_result`` content); only that copy is
    rendered. If redaction raises anything, ``RedactionFailed`` propagates and
    no prompt exists, so nothing can be sent. ``request`` itself is not
    modified. ``redact`` is for tests (fault injection); it defaults to
    ``lexora.ingress.gate.redact_request_full``.
    """
    import copy

    from lexora.ingress.gate import RedactionFailed, redact_request_full

    check_tool_definitions(request)
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ToolEnvelopeInvalid("relay requires a non-empty 'messages' list")
    check_history(messages)
    match_tool_result(issued_id, messages)
    redacted = copy.deepcopy(dict(request))
    redactor = redact if redact is not None else redact_request_full
    try:
        redactor(redacted)
    except Exception as exc:  # fail closed: any scanner fault sends nothing
        raise RedactionFailed(f"relay history redaction failed: {type(exc).__name__}") from exc
    sections = [f"[system]\n{render_instructions(nonce, declared_tools(request))}"]
    for message in redacted["messages"]:
        role = message.get("role", "user")
        if role not in ("system", "developer", "user", "assistant"):
            raise ToolEnvelopeInvalid(f"relay refuses '{role}' messages")
        content = message.get("content")
        if isinstance(content, list):
            text = "\n".join(_render_block(b) for b in content)
        else:
            text = "" if content is None else str(content)
        sections.append(f"[{role}]\n{text}")
    return "\n\n".join(sections)


def is_relay_request(request: Mapping[str, Any]) -> bool:
    """True when ``request`` carries tools or tool blocks, i.e. it is not a
    plain-text request. With the relay flag off such a request still goes to
    ``request_to_prompt``, which refuses it as before."""
    if request.get("tools"):
        return True
    messages = request.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and block.get("type") in ("tool_use", "tool_result"):
                    return True
    return False
