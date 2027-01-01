"""Ingress gate: redaction and the N-3 route declaration (ADR-14 §7.3).

Source: spirrow-mindwire#482 (ADR-2026-05-31-14 §7.3, read at head
``0a4197d``); Lexora-side design T-naysayer-codex-backend msg-800 §4-§6,
revised in msg-802 (``unrouted`` on the tier, S-1..S-4).

Every route handler that sends a tier request to a backend calls
``apply_ingress`` after building the request it will send and before the
backend is called. For a tier with neither ``redact: true`` nor codex in its
chain it returns the backend unchanged, so every other tier behaves exactly
as before.

* **N-3 route.** For a tier whose chain contains codex AND that names an
  ``unrouted`` backend, a request without
  ``X-Mindwire-N3-Route: v1`` (missing, malformed or another version) never
  reaches codex: the tier's ``unrouted`` backend answers, ``n3_route=absent``
  is logged at INFO with the tier, and a present-but-wrong value is logged
  as ``n3_route_value`` (first 32 characters). The ledger row's ``backend``
  and ``answered_by`` name the backend that answered. The header only
  *permits* codex on a tier that already uses it; on a tier without codex it
  is not read at all. A codex tier without ``unrouted`` (2026-11-10,
  Takahito: every naysayer request goes to codex) does not read it either.
* **Redaction.** For a ``redact: true`` tier every text of the request --
  system, every message, every content block (``tool_use`` input,
  ``thinking`` and unknown block types included; binary media excepted),
  OpenAI ``tool_calls`` / ``function_call`` arguments, a completion prompt,
  an embeddings input -- is redacted in place. Keys of structured data
  (``tool_use`` input, arguments, unknown blocks) are redacted like values;
  a rewritten key that collides with another key of the same object stops
  the request. Tool definitions (``tools`` / ``functions``) are never
  rewritten: any hit in them stops the request. If the scanner raises, the
  request fails and no backend is called (ADR-14 §7.3 失敗したとき).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from lexora.backends.answer_route import AnswerRoute, set_answer_route
from lexora.ingress.context import set_redaction_extent, set_redactions
from lexora.ingress.redact import (
    ASSIGNMENT_MIN_LEN,
    Redactor,
    format_redaction_extent,
    format_redactions,
    is_key_name,
)
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

N3_ROUTE_HEADER = "X-Mindwire-N3-Route"
N3_ROUTE_V1 = "v1"
#: How much of a wrong header value the log keeps (msg-802 §5).
N3_ROUTE_VALUE_LOG_CHARS = 32


class RedactionFailed(Exception):
    """The scanner raised; the request must not reach a backend."""


class KeyCollision(Exception):
    """A redacted JSON key equals another key of the same object.

    Merging the two would silently drop history, so the request is not
    sent (``apply_ingress`` turns this into ``RedactionFailed``). The
    message carries no key text. T-ingress-json-keys-not-redacted msg-1184
    §2; pinned by
    ``tests/test_ingress_gate_redact.py::TestJsonKeys::test_key_collision_raises``."""


class DefinitionRedacted(Exception):
    """A tool definition (``tools`` / ``functions``) holds text the ingress
    rules would change, or is not a list of objects.

    Definitions are the names and shapes the model calls tools by, so they
    are never rewritten; the request is not sent instead. The message
    carries no definition text. T-ingress-json-keys-not-redacted msg-1186
    §3, msg-1190."""


@dataclass(frozen=True)
class TierIngress:
    """A tier's ingress settings, computed once when the router is built."""

    redact: bool
    codex_chain: bool
    unrouted: str | None

    @property
    def active(self) -> bool:
        return self.redact or self.codex_chain


#: Fields that only name or identify things (roles, block types, ids that a
#: later block must match, signatures); never scanned.
_STRUCTURAL_KEYS = frozenset(
    {"type", "role", "id", "tool_use_id", "tool_call_id", "name", "media_type", "signature", "cache_control"}
)
#: Binary parts: their payload is base64 media, not text, and redacting it
#: would only corrupt the media. Passed through.
_BINARY_PART_TYPES = frozenset({"image", "image_url", "input_audio", "redacted_thinking"})


def _redact_json(
    value: Any, redactor: Redactor, *, sensitive: bool = False, skip: frozenset[str] = frozenset()
) -> Any:
    """Redact structured data (an Anthropic ``tool_use`` input, parsed
    OpenAI tool-call arguments, an unknown block).

    Every string is scanned as text. A JSON member is D-1's key line in
    another syntax (``"password": ...``), so a member whose name matches the
    D-1 key names has its value redacted under the same rule -- 8+ characters
    as serialized, quotes included -- and when that value is an object or a
    list, every scalar in it is redacted (the window's "redact more when
    unsure", without a line count to apply). ``skip`` names structural
    keys left alone at this level only: deeper down they are user data.

    Every other string key is redacted with the same ``redactor`` as the
    values (so a secret in a key and in a text gets the same ``#n``), and
    counted. The D-1 key-name test is made on the key as sent, before it is
    rewritten. A rewritten key equal to another key of the same object
    raises ``KeyCollision`` (T-ingress-json-keys-not-redacted msg-1184,
    msg-1188 §A; pinned by ``tests/test_ingress_gate_redact.py::TestJsonKeys``)."""
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key in skip and not sensitive:
                new_key: Any = key
                new_item = item
            else:
                key_sensitive = sensitive or (isinstance(key, str) and is_key_name(key))
                new_key = redactor.redact(key) if isinstance(key, str) else key
                if new_key != key and new_key in value:
                    raise KeyCollision("a redacted key collides with another key")
                new_item = _redact_json(item, redactor, sensitive=key_sensitive)
            if new_key in out:
                raise KeyCollision("a redacted key collides with another key")
            out[new_key] = new_item
        return out
    if isinstance(value, list):
        return [_redact_json(item, redactor, sensitive=sensitive) for item in value]
    if sensitive and value is not None and not isinstance(value, bool):
        serialized = json.dumps(value, ensure_ascii=False)
        if len(serialized) >= ASSIGNMENT_MIN_LEN:
            return redactor.label_assignment(serialized)
    if isinstance(value, str):
        return redactor.redact(value)
    return value


def _redact_arguments(arguments: Any, redactor: Redactor) -> Any:
    """OpenAI ``function.arguments``: a JSON string. Valid JSON is redacted
    structurally and serialized back, so it stays valid JSON; anything else
    is redacted as text."""
    if not isinstance(arguments, str):
        return _redact_json(arguments, redactor)
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return redactor.redact(arguments)
    before = sum(redactor.counts.values())
    redacted = _redact_json(parsed, redactor)
    if sum(redactor.counts.values()) == before:
        return arguments  # nothing found: keep the caller's exact bytes
    return json.dumps(redacted, ensure_ascii=False)


def _redact_part(part: dict[str, Any], redactor: Redactor) -> dict[str, Any]:
    kind = part.get("type")
    if kind == "text" and isinstance(part.get("text"), str):
        return {**part, "text": redactor.redact(part["text"])}
    if kind == "tool_result" and "content" in part:
        rest = _redact_json({k: v for k, v in part.items() if k != "content"}, redactor, skip=_STRUCTURAL_KEYS)
        return {**rest, "content": _redact_content(part["content"], redactor)}
    if kind in _BINARY_PART_TYPES:
        return part
    # tool_use (``input``), thinking, document, and any block type this gate
    # does not know: every string in it is scanned (fail closed).
    return _redact_json(part, redactor, skip=_STRUCTURAL_KEYS)  # type: ignore[no-any-return]


def _redact_content(content: Any, redactor: Redactor) -> Any:
    """Redact an OpenAI/Anthropic message ``content`` (str or part list)."""
    if isinstance(content, str):
        return redactor.redact(content)
    if isinstance(content, list):
        out: list[Any] = []
        for part in content:
            if isinstance(part, str):
                out.append(redactor.redact(part))
            elif isinstance(part, dict):
                out.append(_redact_part(part, redactor))
            else:
                out.append(part)
        return out
    return content


def _redact_message(message: dict[str, Any], redactor: Redactor) -> None:
    """Redact one message in place (see ``redact_request``)."""
    for key, value in list(message.items()):
        if key in _STRUCTURAL_KEYS:
            continue
        if key == "content":
            message[key] = _redact_content(value, redactor)
        elif key == "tool_calls" and isinstance(value, list):
            message[key] = [_redact_tool_call(call, redactor) for call in value]
        elif key == "function_call" and isinstance(value, dict):
            message[key] = _redact_tool_call({"function": value}, redactor)["function"]
        else:
            message[key] = _redact_json(value, redactor)


def _redact_tool_call(call: Any, redactor: Redactor) -> Any:
    if not isinstance(call, dict):
        return _redact_json(call, redactor)
    function = call.get("function")
    rest = _redact_json({k: v for k, v in call.items() if k != "function"}, redactor, skip=_STRUCTURAL_KEYS)
    if not isinstance(function, dict):
        return {**rest, **({"function": _redact_json(function, redactor)} if "function" in call else {})}
    fn_rest = _redact_json({k: v for k, v in function.items() if k != "arguments"}, redactor, skip=_STRUCTURAL_KEYS)
    if "arguments" in function:
        fn_rest["arguments"] = _redact_arguments(function["arguments"], redactor)
    return {**rest, "function": fn_rest}


def redact_request(request: dict[str, Any]) -> Counter[str]:
    """Redact every text of ``request`` in place; return counts by kind
    (``redact_request_full`` also gives the extent)."""
    return redact_request_full(request).counts


def redact_request_full(request: dict[str, Any]) -> Redactor:
    """Redact every text of ``request`` in place; return the ``Redactor``,
    which holds the counts and the extent (msg-898 P-4).

    Covers every message (which carries the system prompt: the
    ``/v1/messages`` adapter turns ``system`` into the first message) --
    its ``content`` blocks of any type but binary media, OpenAI
    ``tool_calls`` / ``function_call`` arguments and its other text fields
    -- plus ``system`` if still present, ``prompt`` and ``input``.

    ``tools`` and ``functions`` are checked first, not rewritten: see
    ``check_definitions``. A ``None`` value (OpenAI allows ``null`` for
    both) holds no definition and is left as sent (PR-gate on #123;
    pinned by ``tests/test_ingress_gate_redact.py::TestToolDefinitions::
    test_null_definitions_are_left_as_sent``)."""
    for key in ("tools", "functions"):
        definitions = request.get(key)
        if definitions is not None:
            if not isinstance(definitions, list):
                raise DefinitionRedacted(f"'{key}' is not a list")
            for definition in definitions:
                if not isinstance(definition, dict):
                    raise DefinitionRedacted(f"an element of '{key}' is not an object")
                check_definitions(definition)
    redactor = Redactor()
    messages = request.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                _redact_message(message, redactor)
    for key in ("system", "prompt", "input"):
        if key in request:
            request[key] = _redact_content(request[key], redactor)
    return redactor


class IngressBackend:
    """Wraps the backend a gated request goes to.

    Stamps the answer route (unrouted requests) and the redaction counts from
    inside each call, the same way ``FallbackBackend`` stamps its route, so
    the handler's ``cost_tracker.record`` -- which runs in that context --
    sees them. Everything else is delegated to the wrapped backend."""

    def __init__(
        self,
        inner: Any,
        *,
        route: AnswerRoute | None,
        redactions: str | None,
        redaction_extent: str | None = None,
    ) -> None:
        self._inner = inner
        self._route = route
        self._redactions = redactions
        self._redaction_extent = redaction_extent

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def inner(self) -> Any:
        return self._inner

    def _stamp(self) -> None:
        if self._route is not None:
            set_answer_route(self._route)
        set_redactions(self._redactions)
        set_redaction_extent(self._redaction_extent)

    async def chat_completions(self, request: dict[str, Any]) -> dict[str, Any]:
        self._stamp()
        return await self._inner.chat_completions(request)

    async def completions(self, request: dict[str, Any]) -> dict[str, Any]:
        self._stamp()
        return await self._inner.completions(request)

    async def embeddings(self, request: dict[str, Any]) -> dict[str, Any]:
        self._stamp()
        return await self._inner.embeddings(request)

    async def chat_completions_stream(self, request: dict[str, Any], **kwargs: Any) -> AsyncIterator[bytes]:
        self._stamp()
        async for chunk in self._inner.chat_completions_stream(request, **kwargs):
            yield chunk

    async def completions_stream(self, request: dict[str, Any], **kwargs: Any) -> AsyncIterator[bytes]:
        self._stamp()
        async for chunk in self._inner.completions_stream(request, **kwargs):
            yield chunk


def apply_ingress(
    backend_router: Any,
    requested: str,
    n3_route: str | None,
    request: dict[str, Any],
    backend: Any,
) -> Any:
    """Gate one request. Returns the backend to call.

    ``requested`` is the name the caller sent (tier alias or model);
    ``request`` is the dict about to be sent, redacted here in place;
    ``backend`` is what the router resolved for ``requested``.

    Raises ``RedactionFailed`` when the scanner raises."""
    ingress = backend_router.tier_ingress(requested)
    # ``BackendRouter.tier_ingress`` returns ``TierIngress | None`` and
    # nothing else. The isinstance test exists for the route tests that hand
    # the handlers a ``MagicMock`` router (whose attributes are mocks, not
    # tier settings); a real router never takes this branch with a tier.
    if not isinstance(ingress, TierIngress) or not ingress.active:
        return backend

    route: AnswerRoute | None = None
    if ingress.codex_chain and ingress.unrouted is not None and n3_route != N3_ROUTE_V1:
        # S-3 guarantees a configured, codex-free ``unrouted`` here. A codex
        # tier without ``unrouted`` (allowed since 2026-11-10) skips this:
        # every request goes to its backend, declared or not.
        unrouted_name = ingress.unrouted
        target = backend_router.get_backend_by_name(unrouted_name)
        if target is None:  # unreachable after the startup checks
            raise RuntimeError(f"tier '{requested}' has no usable 'unrouted' backend")
        fields: dict[str, Any] = {"tier": requested, "unrouted": unrouted_name}
        if n3_route is not None:
            fields["n3_route_value"] = n3_route[:N3_ROUTE_VALUE_LOG_CHARS]
        logger.info("n3_route_unrouted", n3_route="absent", **fields)
        # The type comes from the router's table for the resolved name, never
        # from the tier's backend (Einstein advisory 2).
        unrouted_type = backend_router.get_backend_type(unrouted_name)
        if not isinstance(unrouted_type, str):  # unreachable: a configured backend has a type
            raise RuntimeError(f"tier '{requested}' has an 'unrouted' backend with no type")
        route = AnswerRoute(backend=unrouted_name, answered_by=unrouted_name, backend_type=unrouted_type)  # type: ignore[arg-type]
        backend = target

    redactions: str | None = None
    redaction_extent: str | None = None
    if ingress.redact:
        try:
            redactor = redact_request_full(request)
        except Exception as exc:  # noqa: BLE001 - any scanner failure blocks the request
            logger.error("ingress_redaction_failed", tier=requested, error_type=type(exc).__name__)
            raise RedactionFailed(f"redaction failed for tier '{requested}'") from exc
        redactions = format_redactions(redactor.counts)
        redaction_extent = format_redaction_extent(redactor)
        if redactions:
            logger.info(
                "ingress_redacted",
                tier=requested,
                redactions=redactions,
                redaction_extent=redaction_extent,
            )

    return IngressBackend(backend, route=route, redactions=redactions, redaction_extent=redaction_extent)


# ---------------------------------------------------------------------------
# /v1/decide (T-decide-endpoint-bypasses-ingress-redaction, Bohr msg-1154 v1,
# msg-1156 v2, msg-1158 v3; cleared by Einstein)
# ---------------------------------------------------------------------------


class KeyRedacted(Exception):
    """A dict key (or a question name) matched a redaction rule.

    Keys are never rewritten: question names and choice options are the
    answer's keys, so a rewritten key breaks the caller's contract (and two
    keys could collide). The payload must not leave Lexora instead. The
    message carries no key text."""


def check_keys(value: Any) -> None:
    """Raise ``KeyRedacted`` when any dict key at any depth of ``value``
    (lists included) is changed by the ingress rules.

    Uses a throwaway ``Redactor`` so a hit does not count toward the
    request's ``redactions``: nothing is sent, so nothing was redacted.
    Used by the decide path only: the tier path rewrites history keys
    instead (``_redact_json``) and checks tool definitions with
    ``check_definitions`` (T-ingress-json-keys-not-redacted msg-1184 §4)."""
    probe = Redactor()
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str) and probe.redact(key) != key:
                    raise KeyRedacted("a key matched a redaction rule")
                stack.append(child)
        elif isinstance(item, list):
            stack.extend(item)


def check_definitions(value: Any) -> None:
    """Raise ``DefinitionRedacted`` when any string key or string value at
    any depth of ``value`` (lists included) is changed by the ingress rules.

    Each key and each string is scanned on its own, with a throwaway
    ``Redactor``. Structural keys are not skipped, and no D-1 key name
    forces the redaction of what is under it: a schema property named like
    a credential is a type name, not a credential's value. Numbers, bools
    and None are not scanned (T-ingress-json-keys-not-redacted msg-1190;
    pinned by ``tests/test_ingress_gate_redact.py::TestToolDefinitions``)."""
    probe = Redactor()
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str) and probe.redact(key) != key:
                    raise DefinitionRedacted("a tool definition key matched a redaction rule")
                stack.append(child)
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str) and probe.redact(item) != item:
            raise DefinitionRedacted("a tool definition text matched a redaction rule")


@dataclass(frozen=True)
class DecidePayload:
    """What ``redact_decide_payload`` returns: the values to send and the
    redactions made (``kind:count,...``; None when nothing was replaced)."""

    state: str
    questions: dict[str, Any]
    redactions: str | None


def redact_decide_payload(state: str, questions: dict[str, Any]) -> DecidePayload:
    """Redact a ``/v1/decide`` request with the tier rules (D-1 / D-2,
    msg-909) and nothing else.

    * One ``Redactor`` for state and questions, so ``#n`` runs through one
      decision.
    * ``state``: valid JSON is redacted structurally and serialized back
      (``_redact_arguments``), so a compact one-line JSON is not wiped by
      D-1's line rule on a key such as ``max_tokens``; when nothing is found
      the caller's exact bytes are kept. Anything else is redacted as text.
    * ``questions``: every field but ``type`` -- ``instructions`` as text,
      ``criteria`` and every extra field through ``_redact_json``. All of
      them reach the provider, so none is skipped (fail closed).
    * Keys: question names, every key in each spec (nested, lists
      included) and every key of a JSON state are checked first;
      a hit raises ``KeyRedacted`` and nothing is returned.

    ``questions`` maps names to ``QuestionSpec`` (anything with
    ``model_dump``); the result holds new specs of the same class.
    Any other scanner exception propagates: the caller must not send."""
    dumped = {name: spec.model_dump(mode="python") for name, spec in questions.items()}
    check_keys(dumped)  # its top-level keys are the question names
    try:
        parsed_state = json.loads(state)
    except ValueError:
        pass
    else:
        check_keys(parsed_state)

    redactor = Redactor()
    new_state = _redact_arguments(state, redactor)
    new_questions: dict[str, Any] = {}
    for name, spec in questions.items():
        fields = dumped[name]
        out: dict[str, Any] = {}
        for field, value in fields.items():
            if field == "type":
                out[field] = value
            elif field == "instructions" and isinstance(value, str):
                out[field] = redactor.redact(value)
            else:
                out[field] = _redact_json(value, redactor)
        new_questions[name] = type(spec)(**out)
    return DecidePayload(
        state=new_state,
        questions=new_questions,
        redactions=format_redactions(redactor.counts),
    )
