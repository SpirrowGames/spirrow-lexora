"""API routes for Lexora."""

import math
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from lexora import __version__
from lexora.api.anthropic_compat import (
    anthropic_error_body,
    anthropic_stream_from_openai,
    anthropic_to_openai_request,
    extract_user_id,
    openai_to_anthropic_response,
)
from lexora.api.models import (
    ChatCompletionRequest,
    ChatRequest,
    ChatResponse,
    ClassifyTaskRequest,
    ClassifyTaskResponse,
    CompletionRequest,
    EmbeddingsRequest,
    ErrorResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    MessagesRequest,
    ModelAlternative,
    ModelCapabilitiesResponse,
    ModelCapabilityInfo,
    StatsResponse,
)
from lexora.backends.answer_route import (
    current_answer_route,
    served_backend,
    served_backend_type,
)
from lexora.backends.base import BackendError, BackendUpstreamError, UsageSink
from lexora.backends.codex import CodexBackend
from lexora.backends.fallback import FallbackBackend
from lexora.backends.gemini import GeminiBackend
from lexora.backends.gemini import GeminiGovernanceError
from lexora.backends.vllm import VLLMBackend
from lexora.ingress.gate import N3_ROUTE_HEADER, RedactionFailed, apply_ingress
from lexora.services.metrics import STREAM_USAGE_MISSING_TOTAL, MetricsCollector
from lexora.services.model_registry import ModelRegistry
from lexora.services.rate_limiter import RateLimiter
from lexora.services.retry_handler import RetryHandler
from lexora.services.router import BackendRouter
from lexora.services.cost_tracker import CostTracker
from lexora.services.trace import (
    TRACE_HEADER,
    parse_trace_id,
    set_current_trace_id,
)
from lexora.services.stats import StatsCollector
from lexora.services.task_classifier import (
    TaskClassifier,
    TaskClassifierDisabledError,
    TaskClassifierError,
)
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _passthrough_headers(e: BackendUpstreamError) -> dict[str, str] | None:
    """Response headers for a forwarded upstream answer.

    A 429 forwarded without the upstream's ``Retry-After`` is no more
    useful to the caller than the 502 it replaces -- in both cases they
    cannot tell when it is safe to try again. Emitted only when the
    upstream actually sent the header (``retry_after is None`` otherwise),
    and rounded *up* so the value never advertises an earlier retry than
    the upstream allowed.
    """
    if e.retry_after is None:
        return None
    return {"Retry-After": str(max(0, math.ceil(e.retry_after)))}


def _ledger_token_extras(source: UsageSink | Any) -> dict[str, int | None]:
    """The two optional ledger columns, read in one place for every site.

    T-ledger-gemini-thinking-tokens D-4: every ``cost_tracker.record`` call
    (three streaming, six non-streaming, the ``/v1/messages`` translation
    path included) spreads this into its kwargs, so no site writes its own
    read.

    ``source`` is either the per-request ``UsageSink`` (streaming) or the
    OpenAI-shaped ``usage`` dict of a non-streaming response.

    From a dict, both values are taken only when the response carries
    ``lexora_thinking_tokens``, a key only Lexora's ``gemini`` and ``codex``
    backends write. That key is the marker for "this backend measured these";
    the codex backend may put ``None`` under it (or under ``cached_tokens``)
    for a count its CLI did not report, which stays NULL. Without
    it both are None (NULL in the ledger) even if an upstream relayed its own
    ``prompt_tokens_details.cached_tokens``: D-1 fixes NULL to mean "this
    backend is not measured here", and pricing the cache of other vendors is
    outside the design that added these columns.
    """
    if isinstance(source, UsageSink):
        return {
            "tokens_thinking": source.thinking_tokens,
            "tokens_cached_input": source.cached_input_tokens,
        }
    if not isinstance(source, dict) or "lexora_thinking_tokens" not in source:
        return {"tokens_thinking": None, "tokens_cached_input": None}
    details = source.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else 0
    thinking = source.get("lexora_thinking_tokens")
    return {
        # An explicit None under the marker is the codex backend saying "the
        # CLI did not report this" (msg-687 H-2): NULL, not 0. The gemini
        # backend always writes integers, so its rows are unchanged.
        "tokens_thinking": None if thinking is None else int(thinking),
        "tokens_cached_input": None if cached is None else int(cached),
    }


def _record_missing_stream_usage(
    *,
    backend: Any,
    usage_sink: UsageSink,
    completed_normally: bool,
    endpoint: str,
    backend_name: str,
) -> None:
    """Count a stream that should have opened a ledger row and did not.

    The gap this closes is *indistinguishability*, not silence. An empty
    sink at a terminal exit has four causes and the row-opening guard in
    each ``stream_generator``'s ``finally`` (below, not above -- this
    function is defined before its three callers) treats all four the same
    way, because after the fact they look the same:
    a verbatim-relay backend, a client who cut the connection before the
    upstream's final frame, a stream where the count genuinely never
    arrived, and -- the defect -- a backend that parses the count but whose
    parser has stopped matching what the upstream sends.

    The separating fact is one the generator already holds: whether the
    stream reached normal completion, versus arriving in one of the
    ``except`` clauses. Three conjuncts exclude the three legitimate causes
    by construction, and each is written as its own early return so that a
    mutation can drop exactly one of them:

    1. ``backend.fills_usage_sink`` -- the relays do not declare, so they are
       out. A claim about the backend, never about the wire format; the
       router still learns no upstream format from reading it. Do NOT reach
       for ``error_passthrough`` instead: it is an error-shape flag, it is
       set on ``anthropic``, and ``anthropic`` is one of the three that *do*
       fill the sink, so it is anti-correlated with the property wanted here.
    2. ``completed_normally`` -- a disconnect is not a normal completion, so
       a hang-up is out. This is the conjunct that keeps the observable from
       becoming the "fail loudly" alarm that was rejected: turning a client
       hang-up into an alarm is the failure mode, not the defect.
    3. an empty sink -- the negation of the token half of the row-opening
       guard (``prompt_tokens > 0 or completion_tokens > 0``). Outside a
       ``type: fallback`` backend that is the whole guard, so the two cannot
       both fire and cannot both stay silent. Through a fallback wrapper
       ``_should_record`` opens a row even on an empty sink (msg-501), so
       both fire: the row counts the answer, and this counter still says
       the sink was empty, which is the signal it exists for.

    One function called from all three sites, not a fourth inline copy: a
    drift between copies of *this* predicate would change behaviour rather
    than names.

    Counted, not raised, and counted rather than only logged -- a log nobody
    reads is the same silence in a different font. The log line beside it
    carries the same two labels for a reader who is already in the logs.
    """
    if not getattr(backend, "fills_usage_sink", False):
        return
    if not completed_normally:
        return
    if usage_sink.prompt_tokens > 0 or usage_sink.completion_tokens > 0:
        return

    STREAM_USAGE_MISSING_TOTAL.labels(
        backend=backend_name, endpoint=endpoint
    ).inc()
    logger.warning(
        "stream_usage_missing",
        backend=backend_name,
        endpoint=endpoint,
    )


def _should_record(tokens_input: int, tokens_output: int) -> bool:
    """Whether a route handler opens a ``request_costs`` row. Every
    ``cost_tracker.record`` site in this module asks this one predicate.

    ``tokens > 0`` is the long-standing rule: bill what was observed and
    never estimate, so a backend that reported nothing gets no row.

    The exception (T-naysayer-codex-backend msg-501, fixing B-2): an answer
    served through a ``type: fallback`` backend -- ``current_answer_route()``
    is set -- always gets a row, even at zero tokens. B-2 says codex answers
    are *counted*, and mindwire's attestation reads that row
    (``probe=cost-row#...``). Nothing else sets the route, so every other
    path behaves exactly as before. ``_record_missing_stream_usage`` keeps the
    plain ``tokens > 0`` test: it measures whether a backend filled the sink,
    which is a different question from whether a row is opened.
    """
    if tokens_input > 0 or tokens_output > 0:
        return True
    return current_answer_route() is not None


#: Top-level key of the response field that says which backend served a
#: non-streaming chat completion (T-chat-completions-reports-serving-backend).
SERVED_BY_FIELD = "lexora"


def _with_served_by(response: dict[str, Any], backend_router: Any, requested: str) -> dict[str, Any]:
    """``response`` plus ``lexora: {backend, backend_type}``.

    Intended reader: mindwire's question-etiquette judge (Jev), which checks
    the backend that answered before using the answer.

    ``backend`` is ``served_backend`` of the handler's own name -- the value
    ``CostTracker.record`` writes to the ledger's ``backend`` column, i.e. the
    final route after retries and fallback, never the requested ``model``.
    ``backend_type`` is the route's type, else the router's type for that
    name. A new dict is returned: the backend's dict is not mutated, and any
    ``lexora`` key the upstream sent is replaced by Lexora's own value, so an
    upstream cannot vouch for itself. Pinned by
    ``tests/api/test_chat_completions_serving_backend.py``.
    """
    default_name = backend_router.get_backend_name_for_model(requested)
    name = served_backend(default_name)
    default_type = backend_router.get_backend_type(default_name) if isinstance(default_name, str) else None
    backend_type = served_backend_type(default_type)
    return {
        **response,
        SERVED_BY_FIELD: {
            # A real router answers str; route tests hand in MagicMock routers.
            "backend": name if isinstance(name, str) else None,
            "backend_type": backend_type if isinstance(backend_type, str) else None,
        },
    }


def _fail_preflight(
    stats_collector: StatsCollector,
    stats: Any,
    metrics_collector: MetricsCollector | None,
    endpoint: str,
    model: str,
    start_time: float,
    error: BaseException,
) -> None:
    """Close a request that failed in the streaming pre-flight.

    **Every exit from a pre-flight block except "the first chunk was
    grabbed" must pass through here** — not merely every early *return*.
    An exception that leaves the handler is such an exit, and it is the
    one the earlier wording missed: the block used to enumerate the
    exception classes it closed the ledger for, and an enumeration says
    nothing about the classes not in it. The last `except` clause of each
    pre-flight is therefore `BaseException` (`asyncio.CancelledError` is
    not an `Exception`), which closes the ledger and re-raises, so the
    invariant is carried by the structure of the `try` rather than by a
    list of types that has to be kept complete.

    Two reasons it must be closed, and the second is the dangerous one:

    1. Without it the request never reaches the stats collector at all, so
       a caller can hammer a tier with rejected streaming requests and the
       ledger shows zero (the bug this closes). The non-streaming branch of
       the same endpoint has always counted its failures; this makes the
       two branches agree rather than inventing a new policy.
    2. ``record_request_start`` has already ``inc()``'d the ACTIVE_REQUESTS
       gauge and only ``record_request_end`` ``dec()``s it. An exit that
       registers the request but skips this call leaks in-flight count
       permanently -- strictly worse than not counting at all.

    ``streaming=True``: the caller asked for a stream, so the attempt
    belongs with the other streaming outcomes even though the response
    that goes back is JSON.
    """
    stats_collector.complete_request(stats, success=False, error=str(error))
    if metrics_collector:
        metrics_collector.record_request_end(
            endpoint=endpoint,
            model=model,
            status="error",
            duration=time.monotonic() - start_time,
            streaming=True,
        )


def _anthropic_passthrough_body(e: BackendUpstreamError) -> dict[str, Any]:
    """Shape a `BackendUpstreamError` body for /v1/messages passthrough.

    D-4′: an anthropic-type backend's error body is already the
    ``{"type": "error", "error": {...}}`` shape the anthropic SDK parses
    natively, so it can be forwarded verbatim. Anything else (a future
    non-anthropic passthrough backend on /v1/messages, or a plaintext
    error page) is wrapped so the endpoint's response envelope stays
    consistent — the upstream body is preserved inside ``error.upstream``
    rather than dropped, so a shape mismatch never becomes data loss.
    """
    body = e.body
    if isinstance(body, dict) and body.get("type") == "error" and "error" in body:
        return body
    envelope: dict[str, Any] = {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": str(e),
        },
    }
    if body is not None:
        envelope["error"]["upstream"] = body
    return envelope


def _openai_passthrough_body(e: BackendUpstreamError) -> dict[str, Any]:
    """Shape a `BackendUpstreamError` body for OpenAI-family passthrough.

    The OpenAI-family counterpart of `_anthropic_passthrough_body`, and it
    exists for the same reason: **the endpoint's error envelope must stay a
    JSON object.** Handing a non-dict body straight to `JSONResponse`
    serialises it *as* JSON — a plaintext upstream page comes back as the
    JSON string `"<html>...</html>"` under `content-type: application/json`,
    which is a different response shape than every other error this endpoint
    can return. `/v1/messages` has been wrapping that case since D-4′; the
    OpenAI-family endpoints were the half of that decision that got missed.

    A non-JSON body is reachable, not hypothetical: `anthropic.py` sets
    ``body = response.text or None`` when ``response.json()`` fails, and
    ``body = error_text or None`` on the streaming path, and `base.py`
    documents the field as "raw text (str) when the body was not JSON".

    The predicate is **"is it a dict"**, not "is it a str": a JSON body may
    decode to a list or a number, and those serialise into a non-object
    envelope exactly like a string does.

    - dict -> forwarded verbatim, byte-for-byte as today. A passthrough
      backend's own error object already carries the ``error.message`` an
      OpenAI-family client reads, so wrapping it would be the data loss.
    - anything else (str / list / number) -> wrapped, with the original
      body preserved under ``error.upstream`` rather than dropped (D-4′:
      a shape mismatch must never become data loss).
    - ``None`` -> the same envelope without ``error.upstream``. This is the
      one deliberate shape change: the previous ``{"error": {"message":
      ...}}`` gains a ``type``, so all four call sites emit one envelope
      instead of two near-identical ones. No test pinned the old shape.
    """
    body = e.body
    if isinstance(body, dict):
        return body
    envelope: dict[str, Any] = {
        "error": {
            "type": "upstream_error",
            "message": str(e),
        },
    }
    if body is not None:
        envelope["error"]["upstream"] = body
    return envelope


def get_backend(request: Request) -> VLLMBackend:
    """Get default vLLM backend from app state."""
    return request.app.state.backend


def get_backend_router(request: Request) -> BackendRouter:
    """Get backend router from app state."""
    return request.app.state.backend_router


def get_stats_collector(request: Request) -> StatsCollector:
    """Get stats collector from app state."""
    return request.app.state.stats_collector


def get_retry_handler(request: Request) -> RetryHandler:
    """Get retry handler from app state."""
    return request.app.state.retry_handler


def get_rate_limiter(request: Request) -> RateLimiter:
    """Get rate limiter from app state."""
    return request.app.state.rate_limiter


def is_rate_limit_enabled(request: Request) -> bool:
    """Check if rate limiting is enabled."""
    return getattr(request.app.state, "rate_limit_enabled", True)


def get_metrics_collector(request: Request) -> MetricsCollector | None:
    """Get metrics collector from app state."""
    return getattr(request.app.state, "metrics_collector", None)


def get_model_registry(request: Request) -> ModelRegistry | None:
    """Get model registry from app state."""
    return getattr(request.app.state, "model_registry", None)


def get_task_classifier(request: Request) -> TaskClassifier | None:
    """Get task classifier from app state."""
    return getattr(request.app.state, "task_classifier", None)


def get_cost_tracker(request: Request) -> CostTracker | None:
    """Get cost tracker from app state.

    Ledger coverage, as of PR #118. Every row in `request_costs` is written
    through this dependency, so the table below is what `/stats/costs` and
    `/stats/costs/recent` are summing over.

    The streaming column is per-backend and conditional, so it says *when* a
    row appears rather than whether one does. `if filled` means the routed
    backend wrote a count into the request's `UsageSink`, judged by the same
    `tokens_input > 0 or tokens_output > 0` guard the non-streaming sites use.

        endpoint               non-streaming     streaming
        /v1/chat/completions   records a row     records a row if filled
        /v1/completions        records a row     records a row if filled
        /v1/embeddings         records a row     (no streaming form)
        /generate              records a row     (no streaming form)
        /chat                  records a row     (no streaming form)
        /v1/messages           records a row     records a row if filled

    The second column below is each backend class's declaration,
    ``Backend.fills_usage_sink``, and nothing more: one bit per class. A `no`
    there does not mean no stream of that backend ever fills the sink -- a
    class can fill it on one stream and not another (`vllm`). What each
    stream actually does is in the `why` column, and that column is not
    checked by anything.

        backend             fills_usage_sink why
        anthropic           yes              already parses `message_start`
                                             and `message_delta`
        claude_code         yes              the CLI's `result` event, read
                                             with `_tokens_from_result`
        gemini              yes              `usageMetadata` on the events it
                                             already decodes
        codex               yes              the `turn.completed` usage; that
                                             event's shape is ASSUMED, not
                                             measured (`codex.py`)
        fallback            yes              forwards the sink to whichever
                                             side answers: codex, or gemini
        openai_compatible   no               relays bytes verbatim, and the
                                             number is not in those bytes
        vllm                no               split: the chat stream does fill
                                             it (row when the upstream sends
                                             the usage event, always
                                             requested); the completions
                                             stream does not (no row), so
                                             the class declares False

    The declaration is what lets a handler tell the *defect* -- a declaring
    backend whose stream completed normally and still left the sink empty
    -- from the legitimate silences below, and count it
    (``lexora_stream_usage_missing_total``). The table and the declarations
    must be changed together. `tests/api/test_cost_tracker_coverage_table.py` checks that
    the table's names are exactly the configurable backend types and that
    each `yes`/`no` agrees with the declaration of the class the test maps
    that name to; whether that name-to-class mapping is right is left to
    review, and the `why` column is not checked.
    `vllm` is the one split
    row: its chat stream fills the sink but the class stays False, because
    the flag is per class and its completions stream does not fill, so
    declaring would count every streamed `/v1/completions` as the defect.
    The counter therefore does not watch vLLM chat; tests pin it instead.

    Cases that still open no row: a stream through `openai_compatible`, a
    `/v1/completions` stream routed to `vllm`, and a stream the client cuts
    before the upstream's final frame (usage arrives in that frame). All mean
    "no count was observed", never "the request was free" -- nothing here
    estimates. The first two are **selectable by the caller**: choosing that
    backend or endpoint leaves no row. That is known and stated, not
    accidental. They stay open because nobody has measured how those
    upstreams treat `stream_options`, and a guess could break the path.

    Decided 2026-10-21 (T-streaming-ledger-row msg-879/msg-880, after the
    msg-874 probe and the msg-760 log survey): `vllm`'s chat stream always
    sends `stream_options.include_usage: true` upstream, whatever the caller
    asked, and the verbatim relay therefore hands every caller one extra
    final event, `"choices": []` plus `usage`. The backend reads the count
    from a side copy of each chunk just before yielding it unchanged, so a
    client that hangs up on the last chunk still leaves the count behind; the
    reader is synchronous and catches its own errors, so the relay never
    depends on it (msg-890). Details: `backends/vllm.py`.

    Until 2026-09-06 the four middle non-streaming cells read "no row" too.
    Those handlers computed `tokens_input` / `tokens_output` for the stats
    collector and dropped them, and did not take this dependency at all. No
    comment recorded a reason, so the split between the recorded pair and the
    silent four tracked which handlers had been edited rather than a decision
    about what to bill. `/stats/costs` totals are larger from that date on:
    added coverage, not double counting -- the two pre-existing call sites are
    untouched and no past row was rewritten.

    Until 2026-09-07 the three streaming cells read "no row" too, over a
    reason that was wrong: that a count there would have to come from reading
    SSE frames mid-relay. Only two of the five backends relay. The other three
    parse the upstream themselves and build the OpenAI frames out of dicts
    they have already decoded, so in those the count is a live Python object
    one scope from the `yield` -- there was no parser to place. Each of those
    three fills a per-request `UsageSink` (`backends/base.py`) with what it
    already holds, and each `stream_generator` opens the row from that sink in
    a `finally`, so every terminal exit is covered without the router learning
    a single upstream format.

    On 2026-09-07 that sentence said "each backend" while this table's own
    `claude_code` and `gemini` cells four lines above read "not yet": the
    prose described the design and the table described the tree, and they were
    two paragraphs apart in one docstring. `anthropic` was wired first
    deliberately (its count is split across two events, the hardest shape),
    the other two followed here, and the sentence is now scoped to the three
    it is true of. The relay pair is not among them and no wording should
    imply otherwise.
    """
    return getattr(request.app.state, "cost_tracker", None)


def get_n3_route(request: Request) -> str | None:
    """The raw ``X-Mindwire-N3-Route`` header, or None (ADR-14 §7.3).

    Read verbatim: ``apply_ingress`` treats anything but ``v1`` as absent."""
    return request.headers.get(N3_ROUTE_HEADER)


def _apply_ingress(
    backend_router: BackendRouter,
    requested: str,
    n3_route: str | None,
    request_dict: dict[str, Any],
    backend: Any,
) -> Any:
    """``lexora.ingress.gate.apply_ingress`` for a route handler.

    Called by every handler that sends a tier request, after the request it
    will send is built and before any backend call or stats bookkeeping. A
    scanner failure answers 500 and calls no backend (ADR-14 §7.3)."""
    try:
        return apply_ingress(backend_router, requested, n3_route, request_dict, backend)
    except RedactionFailed as e:
        raise HTTPException(
            status_code=500,
            detail="request redaction failed; the request was not sent to any backend",
        ) from e


def get_trace_id(request: Request) -> str | None:
    """Validated ``X-Mindwire-Trace`` of this request (T-cost-row-trace-id).

    None when the header is absent, invalid (see ``services.trace``), or sent
    more than once -- a repeated header has no single value to record, so it
    is rejected rather than one copy being picked. Never fails the request.

    This only returns the value. The handler both passes it to
    ``cost_tracker.record`` and calls ``set_current_trace_id`` itself: a sync
    dependency runs in a threadpool, so a context variable set here would not
    reach the handler or the shadow task it spawns.
    """
    values = request.headers.getlist(TRACE_HEADER)
    if len(values) > 1:
        logger.warning("trace_id_rejected", reason="multiple", count=len(values))
        return None
    return parse_trace_id(values[0] if values else None)


def check_rate_limit(
    user_id: str | None,
    rate_limiter: RateLimiter,
    enabled: bool,
    metrics_collector: MetricsCollector | None = None,
) -> None:
    """Check rate limit for user.

    Args:
        user_id: User identifier (None uses "anonymous").
        rate_limiter: Rate limiter instance.
        enabled: Whether rate limiting is enabled.
        metrics_collector: Optional metrics collector for recording rejections.

    Raises:
        HTTPException: If rate limited (429).
    """
    if not enabled:
        return

    effective_user_id = user_id or "anonymous"
    if not rate_limiter.consume(effective_user_id):
        wait_time = rate_limiter.time_until_allowed(effective_user_id)

        # Record rate limit rejection in metrics
        if metrics_collector:
            metrics_collector.record_rate_limit_rejection(effective_user_id)

        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {wait_time:.1f} seconds.",
            headers={"Retry-After": str(int(wait_time) + 1)},
        )


@router.post(
    "/v1/chat/completions",
    response_model=None,
    responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def chat_completions(
    request: ChatCompletionRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    retry_handler: RetryHandler = Depends(get_retry_handler),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> dict[str, Any] | StreamingResponse:
    """Proxy chat completion request to vLLM.

    Args:
        request: OpenAI-compatible chat completion request.
        backend_router: Backend router for model routing.
        stats_collector: Statistics collector.
        retry_handler: Retry handler.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.

    Returns:
        OpenAI-compatible chat completion response or streaming response.
    """
    endpoint = "/v1/chat/completions"
    set_current_trace_id(trace_id)

    # Check rate limit
    check_rate_limit(request.user, rate_limiter, rate_limit_enabled, metrics_collector)

    # Get backend for the requested model
    backend = backend_router.get_backend_for_model(request.model)
    resolved_model = backend_router.resolve_model(request.model)

    # Convert to dict, excluding None values
    request_dict = request.model_dump(exclude_none=True)
    request_dict["model"] = resolved_model
    backend = _apply_ingress(backend_router, request.model, n3_route, request_dict, backend)

    # Handle streaming request
    if request.stream:
        # Register the request BEFORE the pre-flight. A pre-flight that
        # rejects still consumed an upstream call, so it must appear in the
        # ledger exactly like the non-streaming branch below; every early
        # return inside the block closes it via `_fail_preflight`.
        stats = stats_collector.start_request(
            endpoint=endpoint,
            model=request.model,
            user_id=request.user,
        )
        start_time = time.monotonic()

        # Record metrics start
        if metrics_collector:
            metrics_collector.record_request_start(endpoint)

        # The ledger's carrier for this request, and the reason it is a local
        # rather than an attribute on `backend`: backend instances are built
        # once by `BackendRouter.__init__` and held on `app.state`, so one
        # instance serves every concurrent request through it. A count parked
        # on the instance would be overwritten by whichever overlapping stream
        # finished last -- the same shape as R-13's `user_id` defect, a number
        # landing on the wrong bill. A local passed into the call cannot be
        # shared by construction. Backends that do not fill it leave it at
        # zero, and the guard below then opens no row.
        usage_sink = UsageSink()

        # Pre-flight the first chunk for passthrough backends so an upstream
        # refusal / auth failure surfaces as a proper HTTP status code
        # (matching /v1/messages, routes.py in the anthropic-compat path)
        # instead of a 200 SSE that closes with an error frame. Once bytes
        # have flowed, only SSE-body passthrough is possible — this is a
        # protocol limit, and the frontier docs note it.
        first_chunk: bytes | None = None
        byte_iter = None
        passthrough = getattr(backend, "error_passthrough", False)
        if passthrough:
            # ★ The sink is passed HERE, on the passthrough path too. Read
            # the next three lines before reading `stream_generator` below.
            byte_iter = backend.chat_completions_stream(
                request_dict, usage_sink=usage_sink
            ).__aiter__()
            try:
                first_chunk = await byte_iter.__anext__()
            except StopAsyncIteration:
                first_chunk = None
            except BackendUpstreamError as e:
                logger.warning(
                    "chat_completion_stream_upstream_passthrough",
                    model=request.model,
                    upstream_status=e.status_code,
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                content = _openai_passthrough_body(e)
                return JSONResponse(
                    status_code=e.status_code,
                    content=content,
                    headers=_passthrough_headers(e),
                )
            except BackendError as e:
                logger.error(
                    "chat_completion_stream_preflight_error",
                    model=request.model,
                    error=str(e),
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                raise HTTPException(status_code=502, detail=str(e)) from e
            # ★ Last clause on purpose. The three above enumerate exception
            # *classes*; this one carries the invariant itself, so a class
            # nobody listed (a bare `RuntimeError` out of `_map_model` /
            # `_to_anthropic_request` / `_to_gemini_request`, an httpx error
            # it does not wrap, or `asyncio.CancelledError` — which is not an
            # `Exception`) still closes the ledger instead of leaking
            # ACTIVE_REQUESTS. `StopAsyncIteration` is an `Exception`, so the
            # clause above it still wins. `raise` re-raises the original:
            # a cancellation is not turned into an HTTP answer, and an
            # `HTTPException` raised inside a sibling `except` clause does not
            # re-enter this `try`, so the ledger is never closed twice.
            except BaseException as e:
                logger.error(
                    "chat_completion_stream_preflight_unhandled",
                    model=request.model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                raise

        async def stream_generator() -> AsyncIterator[bytes]:
            # ★ Initialised before the `try` on purpose: the `finally` reads
            # it on every exit including the ones that never enter the body,
            # and a name bound only inside the `try` would raise
            # `UnboundLocalError` out of the `finally` on exactly the paths
            # this is here to describe. False is also the right answer for
            # them -- none of them is a normal completion.
            #
            # A local flag set where the body already marks success, NOT a
            # fifth code path and not a new `except`: the `finally` below
            # covers four exits by construction and that is its whole
            # rationale, which this must not erode.
            completed_normally = False
            try:
                # ★ THIS BRANCH DOES NOT BYPASS THE PARSER -- it *is* the
                # parser. `byte_iter` is
                # `backend.chat_completions_stream(request_dict,
                # usage_sink=usage_sink)`, built at line 504 above (:1001 in
                # `completions`, :2186 in `messages`) -- the same generator
                # the `else` calls, with the same sink. A passthrough stream
                # therefore fills the sink and opens a ledger row exactly
                # like a non-passthrough one does.
                #
                # ∴ do NOT exclude `passthrough` from
                # `_record_missing_stream_usage`. `anthropic` is the only
                # backend that carries the flag (`ERROR_PASSTHROUGH_TYPES`)
                # and one of the three that DO fill the sink, so excluding
                # it would blind the counter on the best-instrumented
                # backend against real parser defects -- while an upstream
                # 4xx/5xx is already excluded twice over, by the pre-flight
                # above and by `completed_normally`. Detector:
                # test_a_declaring_passthrough_backend_whose_parser_stopped_matching_IS_counted
                if passthrough and byte_iter is not None:
                    if first_chunk is not None:
                        yield first_chunk
                    async for chunk in byte_iter:
                        yield chunk
                else:
                    async for chunk in backend.chat_completions_stream(
                        request_dict, usage_sink=usage_sink
                    ):
                        yield chunk

                # Mark as successful on stream completion
                duration = time.monotonic() - start_time
                completed_normally = True
                stats_collector.complete_request(stats, success=True)

                # Record metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="success",
                        duration=duration,
                        streaming=True,
                    )

                logger.info(
                    "chat_completion_stream_success",
                    model=request.model,
                    duration=duration,
                )
            except BackendError as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                # Record error metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.error(
                    "chat_completion_stream_error",
                    model=request.model,
                    error=str(e),
                )
                raise
            except Exception as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                # Record error metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.exception(
                    "chat_completion_stream_unexpected_error",
                    model=request.model,
                )
                raise
            # ★ Last clause on purpose, and the mirror of the pre-flight's.
            # `asyncio.CancelledError` is a `BaseException`, so a client that
            # hangs up *after* bytes have flowed lands here and nowhere else:
            # the clause above enumerates `Exception` and never sees it, and
            # the ledger would keep the request in-flight forever
            # (`_fail_preflight` states that invariant; this is its other
            # half). `logger.error`, not `logger.exception` -- a disconnect is
            # not a crash and a traceback per hang-up is noise -- and
            # `error_type` because a bare `CancelledError` stringifies to "".
            # `success=False` and the level are deliberately left as they are,
            # to agree with `_fail_preflight` on the same exception class;
            # whether a disconnect is a *failure* is not settled here.
            except BaseException as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.error(
                    "chat_completion_stream_unhandled",
                    model=request.model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
            # ★ `finally`, not a fifth `except`. The row is owed at EVERY
            # terminal exit of the relay -- success, `BackendError`,
            # `Exception`, and the `BaseException` a mid-stream disconnect
            # arrives as -- and one `finally` covers all four by construction,
            # where four copies would have to be kept in step by hand and the
            # next clause anyone adds would silently miss the ledger. It runs
            # once per generator, so it cannot double-count, and
            # `CostTracker.record` swallows its own exceptions, so accounting
            # cannot turn a delivered stream into a 500. Inside the generator
            # and not after the `return StreamingResponse(...)` below, because
            # that `return` happens before a single byte is sent.
            #
            # Guard: `_should_record`, the predicate every record site uses. A
            # backend that filled nothing leaves the sink at zero and no row is
            # opened -- which is why the two verbatim-relay backends need no
            # special case, and why an early disconnect usually bills nothing
            # (usage arrives in the upstream's final frame). A known limit,
            # stated: bill what was observed, never estimate. The metrics side
            # of a disconnect is a different collector --
            # `tests/api/test_stream_disconnect_accounting.py`.
            finally:
                if cost_tracker and _should_record(
                    usage_sink.prompt_tokens, usage_sink.completion_tokens
                ):
                    cost_tracker.record(
                        model=resolved_model,
                        endpoint=endpoint,
                        tokens_input=usage_sink.prompt_tokens,
                        tokens_output=usage_sink.completion_tokens,
                        backend=backend_router.get_backend_name_for_model(
                            request.model
                        ),
                        user_id=request.user,
                        duration=time.monotonic() - start_time,
                        tier=(
                            request.model
                            if backend_router.is_tier(request.model)
                            else None
                        ),
                        trace_id=trace_id,
                        **_ledger_token_extras(usage_sink),
                    )
                # ★ The other half of the same `finally`, and mutually
                # exclusive with the block above by construction: this can
                # only fire on an empty sink, which is exactly the case in
                # which that guard opened no row. Silence that should have
                # been a row, made countable. The predicate itself lives in
                # `_record_missing_stream_usage` -- one copy, called from all
                # three sites, because a drift between copies of *this* one
                # would change behaviour and not merely names.
                _record_missing_stream_usage(
                    backend=backend,
                    usage_sink=usage_sink,
                    completed_normally=completed_normally,
                    endpoint=endpoint,
                    backend_name=backend_router.get_backend_name_for_model(
                        request.model
                    ),
                )

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming request
    stats = stats_collector.start_request(
        endpoint=endpoint,
        model=request.model,
        user_id=request.user,
    )
    start_time = time.monotonic()

    # Record metrics start
    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:
        async def do_request() -> dict[str, Any]:
            return await backend.chat_completions(request_dict)

        # `error_passthrough` backends (e.g. frontier) must not have their
        # rate-limit / decline retried into extra billed calls: passing an
        # empty tuple to `retryable_exceptions` disables retry without any
        # new machinery — the existing handler simply catches nothing.
        retryable = (
            ()
            if getattr(backend, "error_passthrough", False)
            else None
        )
        response, retries = await retry_handler.execute(
            do_request, retryable_exceptions=retryable
        )

        # Extract token counts from response if available
        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = usage.get("completion_tokens", 0)
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        # Record metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                retries=retries,
            )

        # Record cost. The tier alias (if any) goes to its own column; the
        # `model` column carries the resolved concrete model ID rather than
        # the caller's alias, so pricing is looked up against the name that
        # was actually served.
        #
        # That resolved ID is an upstream model ID for the metered HTTP
        # backends only. The `claude-code-*` names are Lexora-local: the
        # `claude_code` backend shells out to the Claude Code CLI instead
        # of issuing a metered request, and one invocation can be served by
        # more than one upstream model. Those IDs are therefore absent from
        # `DEFAULT_PRICING` on purpose, and their rows land on
        # `cost_usd=0.0` / `pricing_known=0` -- "we cannot say" rather than
        # a rate. The reasoning and the measurements are in the `NOTE` on
        # `DEFAULT_PRICING` in `services/cost_tracker.py`; the behaviour is
        # fenced by `TestSubscriptionBackendIsNotPriced` in
        # `tests/services/test_cost_tracker.py`.
        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(request.model),
                user_id=request.user,
                duration=duration,
                tier=request.model if backend_router.is_tier(request.model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "chat_completion_success",
            model=request.model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        return _with_served_by(response, backend_router, request.model)

    except BackendUpstreamError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )
        # Passthrough: forward the upstream status and body verbatim.
        # Non-passthrough backends (existing behaviour) still get 502 with a
        # stringified detail so the pre-frontier response shape is unchanged.
        if getattr(backend, "error_passthrough", False):
            logger.warning(
                "chat_completion_upstream_passthrough",
                model=request.model,
                upstream_status=e.status_code,
            )
            content = _openai_passthrough_body(e)
            return JSONResponse(
                status_code=e.status_code,
                content=content,
                headers=_passthrough_headers(e),
            )
        logger.error("chat_completion_error", model=request.model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except BackendError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )

        logger.error("chat_completion_error", model=request.model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )
        logger.exception("chat_completion_unexpected_error", model=request.model)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post(
    "/v1/completions",
    response_model=None,
    responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def completions(
    request: CompletionRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    retry_handler: RetryHandler = Depends(get_retry_handler),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> dict[str, Any] | StreamingResponse:
    """Proxy completion request to vLLM.

    Args:
        request: OpenAI-compatible completion request.
        backend_router: Backend router for model routing.
        stats_collector: Statistics collector.
        retry_handler: Retry handler.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.
        cost_tracker: Cost tracker.

    Returns:
        OpenAI-compatible completion response or streaming response.
    """
    endpoint = "/v1/completions"
    set_current_trace_id(trace_id)

    # Check rate limit
    check_rate_limit(request.user, rate_limiter, rate_limit_enabled, metrics_collector)

    # Get backend for the requested model
    backend = backend_router.get_backend_for_model(request.model)
    resolved_model = backend_router.resolve_model(request.model)

    # Convert to dict, excluding None values
    request_dict = request.model_dump(exclude_none=True)
    request_dict["model"] = resolved_model
    backend = _apply_ingress(backend_router, request.model, n3_route, request_dict, backend)

    # Handle streaming request
    if request.stream:
        # Registered before the pre-flight for the same reason as
        # /v1/chat/completions: a rejected pre-flight is still a request.
        stats = stats_collector.start_request(
            endpoint=endpoint,
            model=request.model,
            user_id=request.user,
        )
        start_time = time.monotonic()

        # Record metrics start
        if metrics_collector:
            metrics_collector.record_request_start(endpoint)

        # Per-request, never on the backend instance. See the comment on the
        # same line in `chat_completions` above.
        usage_sink = UsageSink()

        # D-4′: mirror the /v1/chat/completions streaming pre-flight for
        # passthrough backends so a refusal / auth failure yields the real
        # HTTP status instead of a 200 SSE that closes with an error frame.
        first_chunk: bytes | None = None
        byte_iter = None
        passthrough = getattr(backend, "error_passthrough", False)
        if passthrough:
            # ★ The sink is passed HERE, on the passthrough path too. Same
            # construction as `chat_completions` above, same consequence.
            byte_iter = backend.completions_stream(
                request_dict, usage_sink=usage_sink
            ).__aiter__()
            try:
                first_chunk = await byte_iter.__anext__()
            except StopAsyncIteration:
                first_chunk = None
            except BackendUpstreamError as e:
                logger.warning(
                    "completion_stream_upstream_passthrough",
                    model=request.model,
                    upstream_status=e.status_code,
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                content = _openai_passthrough_body(e)
                return JSONResponse(
                    status_code=e.status_code,
                    content=content,
                    headers=_passthrough_headers(e),
                )
            except BackendError as e:
                logger.error(
                    "completion_stream_preflight_error",
                    model=request.model,
                    error=str(e),
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                raise HTTPException(status_code=502, detail=str(e)) from e
            # ★ Last clause on purpose. The three above enumerate exception
            # *classes*; this one carries the invariant itself, so a class
            # nobody listed (a bare `RuntimeError` out of `_map_model` /
            # `_to_anthropic_request` / `_to_gemini_request`, an httpx error
            # it does not wrap, or `asyncio.CancelledError` — which is not an
            # `Exception`) still closes the ledger instead of leaking
            # ACTIVE_REQUESTS. `StopAsyncIteration` is an `Exception`, so the
            # clause above it still wins. `raise` re-raises the original:
            # a cancellation is not turned into an HTTP answer, and an
            # `HTTPException` raised inside a sibling `except` clause does not
            # re-enter this `try`, so the ledger is never closed twice.
            except BaseException as e:
                logger.error(
                    "completion_stream_preflight_unhandled",
                    model=request.model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                _fail_preflight(
                    stats_collector,
                    stats,
                    metrics_collector,
                    endpoint,
                    request.model,
                    start_time,
                    e,
                )
                raise

        async def stream_generator() -> AsyncIterator[bytes]:
            # ★ Before the `try`, and set where the body already marks
            # success. See the identical pair in `chat_completions` above.
            completed_normally = False
            try:
                # ★ Not a parser bypass: `byte_iter` is
                # `backend.completions_stream(..., usage_sink=usage_sink)`
                # from line 1001 above. See the full note on the
                # identical branch in `chat_completions`.
                if passthrough and byte_iter is not None:
                    if first_chunk is not None:
                        yield first_chunk
                    async for chunk in byte_iter:
                        yield chunk
                else:
                    async for chunk in backend.completions_stream(
                        request_dict, usage_sink=usage_sink
                    ):
                        yield chunk

                # Mark as successful on stream completion
                duration = time.monotonic() - start_time
                completed_normally = True
                stats_collector.complete_request(stats, success=True)

                # Record metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="success",
                        duration=duration,
                        streaming=True,
                    )

                logger.info(
                    "completion_stream_success",
                    model=request.model,
                    duration=duration,
                )
            except BackendError as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                # Record error metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.error(
                    "completion_stream_error",
                    model=request.model,
                    error=str(e),
                )
                raise
            except Exception as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                # Record error metrics
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.exception(
                    "completion_stream_unexpected_error",
                    model=request.model,
                )
                raise
            # ★ Last clause on purpose: the mid-stream half of the
            # ACTIVE_REQUESTS invariant. See the same clause in
            # `chat_completions` above for why.
            except BaseException as e:
                duration = time.monotonic() - start_time
                stats_collector.complete_request(stats, success=False, error=str(e))

                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=duration,
                        streaming=True,
                    )

                logger.error(
                    "completion_stream_unhandled",
                    model=request.model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
            # ★ `finally`, not a fifth `except`: the ledger half of the same
            # every-exit rule. See the identical clause in `chat_completions`
            # above for why it is a `finally`, why it is inside the generator
            # rather than after the `return`, and what the guard's zero means.
            finally:
                if cost_tracker and _should_record(
                    usage_sink.prompt_tokens, usage_sink.completion_tokens
                ):
                    cost_tracker.record(
                        model=resolved_model,
                        endpoint=endpoint,
                        tokens_input=usage_sink.prompt_tokens,
                        tokens_output=usage_sink.completion_tokens,
                        backend=backend_router.get_backend_name_for_model(
                            request.model
                        ),
                        user_id=request.user,
                        duration=time.monotonic() - start_time,
                        tier=(
                            request.model
                            if backend_router.is_tier(request.model)
                            else None
                        ),
                        trace_id=trace_id,
                        **_ledger_token_extras(usage_sink),
                    )
                # ★ The observable half of the same `finally`. See the
                # identical call in `chat_completions` above, and
                # `_record_missing_stream_usage` for the predicate.
                _record_missing_stream_usage(
                    backend=backend,
                    usage_sink=usage_sink,
                    completed_normally=completed_normally,
                    endpoint=endpoint,
                    backend_name=backend_router.get_backend_name_for_model(
                        request.model
                    ),
                )

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming request
    stats = stats_collector.start_request(
        endpoint=endpoint,
        model=request.model,
        user_id=request.user,
    )
    start_time = time.monotonic()

    # Record metrics start
    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:
        async def do_request() -> dict[str, Any]:
            return await backend.completions(request_dict)

        # D-4′: `error_passthrough` is a property of the backend / tier, not
        # of one endpoint. `/v1/completions` respects it identically to
        # `/v1/chat/completions` so a passthrough tier reached via either
        # OpenAI-family surface behaves the same way — no retry on
        # billed classes, and upstream 4xx/5xx forwarded verbatim.
        retryable = (
            ()
            if getattr(backend, "error_passthrough", False)
            else None
        )
        response, retries = await retry_handler.execute(
            do_request, retryable_exceptions=retryable
        )

        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = usage.get("completion_tokens", 0)
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        # Record metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                retries=retries,
            )

        # Record cost. Same shape as `/v1/chat/completions`: the `model`
        # column takes the resolved concrete ID and the `tier` column takes
        # the alias the caller used. The `claude-code-*` exception recorded
        # at that call site applies here unchanged -- a resolved ID is an
        # upstream model ID only for the metered HTTP backends.
        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(request.model),
                user_id=request.user,
                duration=duration,
                tier=request.model if backend_router.is_tier(request.model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "completion_success",
            model=request.model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        return response

    except BackendUpstreamError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )
        if getattr(backend, "error_passthrough", False):
            logger.warning(
                "completion_upstream_passthrough",
                model=request.model,
                upstream_status=e.status_code,
            )
            content = _openai_passthrough_body(e)
            return JSONResponse(
                status_code=e.status_code,
                content=content,
                headers=_passthrough_headers(e),
            )
        logger.error("completion_error", model=request.model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except BackendError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )

        logger.error("completion_error", model=request.model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )

        logger.exception("completion_unexpected_error", model=request.model)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post(
    "/v1/embeddings",
    responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def embeddings(
    request: EmbeddingsRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> dict[str, Any]:
    """Proxy embeddings request to vLLM.

    Args:
        request: OpenAI-compatible embeddings request.
        backend_router: Backend router for model routing.
        stats_collector: Statistics collector.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.
        cost_tracker: Cost tracker.

    Returns:
        OpenAI-compatible embeddings response.
    """
    endpoint = "/v1/embeddings"
    set_current_trace_id(trace_id)

    # Check rate limit
    check_rate_limit(request.user, rate_limiter, rate_limit_enabled, metrics_collector)

    # Get backend for the requested model
    backend = backend_router.get_backend_for_model(request.model)
    resolved_model = backend_router.resolve_model(request.model)
    request_dict = request.model_dump(exclude_none=True)
    backend = _apply_ingress(backend_router, request.model, n3_route, request_dict, backend)

    stats = stats_collector.start_request(
        endpoint=endpoint,
        model=resolved_model,
        user_id=request.user,
    )
    start_time = time.monotonic()

    # Record metrics start
    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:
        response = await backend.embeddings(request_dict)

        # Extract token counts from response if available
        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = 0  # Embeddings don't have output tokens
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
        )

        # Record metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
            )

        # Record cost. `tokens_output` is always 0 here, which is why the
        # guard is `or` and not `and`. No embedding model is in
        # `DEFAULT_PRICING`, so these rows land on `pricing_known=0` and cost
        # 0.0 -- "no price for this" is a statement; no row was not one.
        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(request.model),
                user_id=request.user,
                duration=duration,
                tier=request.model if backend_router.is_tier(request.model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "embeddings_success",
            model=request.model,
            tokens_input=tokens_input,
        )

        return response

    except BackendError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )

        logger.error("embeddings_error", model=request.model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        # Record error metrics
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=duration,
            )

        logger.exception("embeddings_unexpected_error", model=request.model)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/v1/models")
async def list_models(
    backend_router: BackendRouter = Depends(get_backend_router),
) -> dict[str, Any]:
    """List available models from all backends.

    Args:
        backend_router: Backend router.

    Returns:
        OpenAI-compatible models list response.
    """
    try:
        return await backend_router.list_all_models()
    except BackendError as e:
        logger.error("list_models_error", error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/health", response_model=HealthResponse)
async def health(
    backend_router: BackendRouter = Depends(get_backend_router),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
) -> HealthResponse:
    """Check health status of all backends.

    Args:
        backend_router: Backend router.
        metrics_collector: Prometheus metrics collector.

    Returns:
        Health status response.
    """
    backend_health = await backend_router.health_check()

    # `None` == skipped (`health_check: false`). It is not a health verdict,
    # so it is neither recorded as a metric nor counted toward `status` --
    # folding it into either would turn "we did not ask" into an answer.
    probed = {
        name: healthy
        for name, healthy in backend_health.items()
        if healthy is not None
    }

    if metrics_collector:
        for backend_name, is_healthy in probed.items():
            metrics_collector.set_backend_health(backend_name, is_healthy)

    backends_status = {
        name: "skipped"
        if healthy is None
        else ("healthy" if healthy else "unhealthy")
        for name, healthy in backend_health.items()
    }

    # Determine overall status over the probed subset. `all([])` is True, so
    # the empty case is handled first: with nothing probed there is no
    # evidence for "healthy", and claiming it would be the same mistake as
    # counting a skip as a pass.
    if not probed:
        overall_status = "unknown"
    elif all(probed.values()):
        overall_status = "healthy"
    elif any(probed.values()):
        overall_status = "degraded"
    else:
        overall_status = "unhealthy"

    # Legacy vllm_status for backward compatibility. A skipped or absent
    # default backend reports "unknown" rather than borrowing "healthy".
    default_backend_healthy = backend_health.get("default", True)
    vllm_status = (
        "unknown"
        if default_backend_healthy is None
        else ("healthy" if default_backend_healthy else "unhealthy")
    )

    return HealthResponse(
        status=overall_status,
        backends=backends_status,
        version=__version__,
        vllm_status=vllm_status,
    )


#: The tier ``GET /v1/naysayer/status`` reports on.
NAYSAYER_TIER = "naysayer"


@router.get("/v1/naysayer/status")
async def naysayer_status(
    backend_router: BackendRouter = Depends(get_backend_router),
) -> dict[str, Any]:
    """Which backend answers the naysayer tier, and why codex is closed.

    T-naysayer-codex-backend msg-421 S-1, amended by msg-424 S-1' and
    msg-429 S-1''. Authentication is the same as the other read-only
    operator endpoints (``/health``, ``/stats``, ``/stats/costs``): none in
    Lexora itself. The body carries no prompt, no answer and nothing from
    the CLI's login directory.

    ``codex`` is ``null`` unless the tier's backend is a codex backend. When
    it is, ``codex_disabled_reason`` is ``CodexBackend.codex_availability()``'s
    ``reason`` as is -- the same function the request path calls, so the
    two cannot disagree (msg-424 #1) -- and the endpoint writes nothing: no
    DB row, no ``_in_flight`` change. It may start ``codex --version`` once
    (not during a quota hold), never the model. A state DB that cannot be
    read is ``state_unreadable`` with 200, not a 5xx (msg-423).
    ``inflight_runs`` is the operator's pre-deploy check: restart only at 0
    (msg-421 S-2).

    PR-2b (msg-448 B-1 / B-6): when the tier's backend is a ``type:
    fallback`` wrapper, the ``codex`` block describes its ``primary`` and
    ``primary`` is ``codex`` (``gemini`` in shadow mode, where Gemini
    answers); ``mode`` / ``fallback_since`` / ``fallback_calls`` /
    ``fallback_cost_usd`` / ``shadow_skipped`` come from the wrapper
    (``FallbackBackend.status_fields``), the counts from the ledger. For a
    backend that is not a wrapper they are null, except ``mode``, which is
    ``codex`` for a plain codex backend.
    """
    if not backend_router.is_tier(NAYSAYER_TIER):
        raise HTTPException(status_code=404, detail=f"tier '{NAYSAYER_TIER}' is not configured")
    backend_name = backend_router.get_backend_name_for_model(NAYSAYER_TIER)
    backend = backend_router.get_backend_by_name(backend_name)
    wrapper = backend if isinstance(backend, FallbackBackend) else None
    codex_backend = wrapper.primary if wrapper is not None else backend
    primary: str | None
    if wrapper is not None:
        primary = "gemini" if wrapper.mode == "shadow" else "codex"
    elif isinstance(backend, CodexBackend):
        primary = "codex"
    elif isinstance(backend, GeminiBackend):
        primary = "gemini"
    else:
        primary = None
    codex: dict[str, Any] | None = None
    extra: dict[str, Any] = {
        "mode": None,
        "fallback_since": None,
        "fallback_calls": None,
        "fallback_cost_usd": None,
        "shadow_skipped": None,
    }
    if isinstance(codex_backend, CodexBackend):
        availability = await codex_backend.codex_availability()
        hold = availability.quota_hold_until
        codex = {
            "codex_disabled_reason": availability.reason,
            "quota_hold_until": hold.isoformat() if hold is not None else None,
            "inflight_runs": codex_backend.inflight_runs(),
        }
        if wrapper is not None:
            extra = wrapper.status_fields(availability)
        else:
            extra["mode"] = "codex"
    return {
        "tier": NAYSAYER_TIER,
        "backend": backend_name,
        "primary": primary,
        "codex": codex,
        **extra,
    }


@router.get("/stats", response_model=StatsResponse)
async def stats(
    stats_collector: StatsCollector = Depends(get_stats_collector),
) -> StatsResponse:
    """Get statistics.

    Args:
        stats_collector: Statistics collector.

    Returns:
        Statistics response.
    """
    stats_data = stats_collector.get_stats()
    return StatsResponse(**stats_data)


@router.get("/v1/models/capabilities", response_model=ModelCapabilitiesResponse)
async def get_model_capabilities(
    model_registry: ModelRegistry | None = Depends(get_model_registry),
) -> ModelCapabilitiesResponse:
    """Get all models with their capabilities.

    Returns information about all available models including their
    capabilities and backend information.

    Args:
        model_registry: Model registry instance.

    Returns:
        ModelCapabilitiesResponse with models and capabilities.
    """
    if model_registry is None:
        logger.warning("model_capabilities_request_no_registry")
        return ModelCapabilitiesResponse(
            models=[],
            available_capabilities=[],
            default_model_for_unknown_task=None,
        )

    models = model_registry.get_all_models()
    model_infos = [
        ModelCapabilityInfo(
            id=model.id,
            backend=model.backend,
            backend_type=model.backend_type,
            capabilities=model.capabilities,
            description=model.description,
        )
        for model in models
    ]

    return ModelCapabilitiesResponse(
        models=model_infos,
        available_capabilities=model_registry.get_available_capabilities(),
        default_model_for_unknown_task=model_registry.get_default_model_for_unknown_task(),
    )


@router.post(
    "/v1/classify-task",
    response_model=ClassifyTaskResponse,
    responses={
        503: {"model": ErrorResponse, "description": "Classifier disabled"},
        500: {"model": ErrorResponse, "description": "Classification error"},
    },
)
async def classify_task(
    request: ClassifyTaskRequest,
    task_classifier: TaskClassifier | None = Depends(get_task_classifier),
) -> ClassifyTaskResponse:
    """Classify a task and recommend an appropriate model.

    Uses an LLM to analyze the task description and classify it into
    a capability category, then recommends the most suitable model.

    Args:
        request: ClassifyTaskRequest with task description.
        task_classifier: Task classifier instance.

    Returns:
        ClassifyTaskResponse with recommended model and classification details.

    Raises:
        HTTPException: 503 if classifier is disabled, 500 on classification error.
    """
    if task_classifier is None:
        logger.warning("classify_task_request_no_classifier")
        raise HTTPException(
            status_code=503,
            detail="Task classifier is not configured",
        )

    try:
        result = await task_classifier.classify(request.task_description)

        return ClassifyTaskResponse(
            recommended_model=result.recommended_model,
            task_type=result.task_type,
            confidence=result.confidence,
            reasoning=result.reasoning,
            alternatives=[
                ModelAlternative(model=alt.model, score=alt.score)
                for alt in result.alternatives
            ],
        )

    except TaskClassifierDisabledError:
        logger.warning("classify_task_classifier_disabled")
        raise HTTPException(
            status_code=503,
            detail="Task classifier is disabled",
        )
    except TaskClassifierError as e:
        logger.error("classify_task_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.exception("classify_task_unexpected_error")
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error during task classification: {e}",
        ) from e


def get_default_model(
    model_registry: ModelRegistry | None,
) -> str | None:
    """Get default model from registry.

    Args:
        model_registry: Model registry instance.

    Returns:
        Default model ID or None if not configured.
    """
    if model_registry is None:
        return None
    return model_registry.get_default_model_for_unknown_task()


@router.post(
    "/generate",
    response_model=GenerateResponse,
    responses={
        400: {"model": ErrorResponse, "description": "No model available"},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def generate(
    request: GenerateRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    retry_handler: RetryHandler = Depends(get_retry_handler),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    model_registry: ModelRegistry | None = Depends(get_model_registry),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> GenerateResponse:
    """Simple text generation endpoint.

    This is a convenience endpoint that wraps /v1/completions with simpler
    request/response formats. It's designed for magickit integration.

    Args:
        request: Simple generation request with prompt.
        backend_router: Backend router for model routing.
        stats_collector: Statistics collector.
        retry_handler: Retry handler.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.
        model_registry: Model registry for default model lookup.
        cost_tracker: Cost tracker.

    Returns:
        GenerateResponse with generated text.
    """
    endpoint = "/generate"
    set_current_trace_id(trace_id)

    # Check rate limit
    check_rate_limit(request.user, rate_limiter, rate_limit_enabled, metrics_collector)

    # Determine model to use
    model = request.model
    if not model:
        model = get_default_model(model_registry)
    if not model:
        raise HTTPException(
            status_code=400,
            detail="No model specified and no default model configured",
        )

    # Get backend for the model, then resolve the name -- in that order.
    # Routing keys off the name the caller sent. A tier alias resolves to a
    # concrete model that may be declared by several backends, and
    # `get_backend_for_model` refuses such a name as ambiguous rather than
    # picking a winner (404), so resolving first would break routing for
    # every tier whose concrete model is shared. The shipping config is in
    # exactly that state: `light`, `medium` and `heavy` all resolve to
    # `Qwen3.8-27B`, which three backends declare.
    backend = backend_router.get_backend_for_model(model)
    resolved_model = backend_router.resolve_model(model)

    # Build completions request. The wire field carries the resolved concrete
    # model: a tier alias is a name in Lexora's config and nothing upstream
    # declares it. This is the same two-step `/v1/chat/completions` and
    # `/v1/completions` perform.
    completion_request: dict[str, Any] = {
        "model": resolved_model,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
    }
    # Only send `temperature` when the caller actually chose one. Setting the
    # key to None instead would not help: the Anthropic backend forwards any
    # key that is *present* (`if "temperature" in request`), so a null would
    # reach upstream and be rejected exactly like a bad value.
    if request.temperature is not None:
        completion_request["temperature"] = request.temperature

    # Pass through extra fields
    extra_fields = request.model_dump(
        exclude={"prompt", "max_tokens", "temperature", "model", "user"}
    )
    completion_request.update(extra_fields)
    backend = _apply_ingress(backend_router, model, n3_route, completion_request, backend)

    stats = stats_collector.start_request(
        endpoint=endpoint,
        model=model,
        user_id=request.user,
    )
    start_time = time.monotonic()

    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:

        async def do_request() -> dict[str, Any]:
            return await backend.completions(completion_request)

        response, retries = await retry_handler.execute(do_request)

        # Extract generated text from response
        choices = response.get("choices", [])
        if not choices:
            raise HTTPException(
                status_code=500,
                detail="No choices in completion response",
            )
        text = choices[0].get("text", "")

        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = usage.get("completion_tokens", 0)
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                retries=retries,
            )

        # Record cost. `CostTracker.record` takes the concrete model in
        # `model` and the alias in `tier`; `resolved_model` is the same value
        # the outgoing request carries, so the ledger and the wire agree.
        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(model),
                user_id=request.user,
                duration=duration,
                tier=model if backend_router.is_tier(model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "generate_success",
            model=model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        return GenerateResponse(text=text)

    except BackendError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="error",
                duration=duration,
            )

        logger.error("generate_error", model=model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="error",
                duration=duration,
            )

        logger.exception("generate_unexpected_error", model=model)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "No model available"},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def chat(
    request: ChatRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    retry_handler: RetryHandler = Depends(get_retry_handler),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    model_registry: ModelRegistry | None = Depends(get_model_registry),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> ChatResponse:
    """Simple chat endpoint.

    This is a convenience endpoint that wraps /v1/chat/completions with simpler
    request/response formats. It's designed for magickit integration.

    Args:
        request: Simple chat request with messages.
        backend_router: Backend router for model routing.
        stats_collector: Statistics collector.
        retry_handler: Retry handler.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.
        model_registry: Model registry for default model lookup.
        cost_tracker: Cost tracker.

    Returns:
        ChatResponse with assistant response.
    """
    endpoint = "/chat"
    set_current_trace_id(trace_id)

    # Check rate limit
    check_rate_limit(request.user, rate_limiter, rate_limit_enabled, metrics_collector)

    # Determine model to use
    model = request.model
    if not model:
        model = get_default_model(model_registry)
    if not model:
        raise HTTPException(
            status_code=400,
            detail="No model specified and no default model configured",
        )

    # Get backend for the model, then resolve the name. See the note in
    # `/generate`: routing takes the requested name because the resolved one
    # can be ambiguous across backends, and the wire takes the resolved one
    # because a tier alias names nothing upstream declares.
    backend = backend_router.get_backend_for_model(model)
    resolved_model = backend_router.resolve_model(model)

    # Build chat completions request
    chat_request: dict[str, Any] = {
        "model": resolved_model,
        "messages": [msg.model_dump() for msg in request.messages],
        "max_tokens": request.max_tokens,
    }
    # See the note in the /generate handler: present-but-null is forwarded.
    if request.temperature is not None:
        chat_request["temperature"] = request.temperature

    # Pass through extra fields
    extra_fields = request.model_dump(
        exclude={"messages", "max_tokens", "temperature", "model", "user"}
    )
    chat_request.update(extra_fields)
    backend = _apply_ingress(backend_router, model, n3_route, chat_request, backend)

    stats = stats_collector.start_request(
        endpoint=endpoint,
        model=model,
        user_id=request.user,
    )
    start_time = time.monotonic()

    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:

        async def do_request() -> dict[str, Any]:
            return await backend.chat_completions(chat_request)

        response, retries = await retry_handler.execute(do_request)

        # Extract response text from choices
        choices = response.get("choices", [])
        if not choices:
            raise HTTPException(
                status_code=500,
                detail="No choices in chat completion response",
            )
        message = choices[0].get("message", {})
        response_text = message.get("content", "")

        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = usage.get("completion_tokens", 0)
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                retries=retries,
            )

        # Record cost. Same shape as `/generate`: `resolved_model` in the
        # `model` column, the alias in `tier`.
        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(model),
                user_id=request.user,
                duration=duration,
                tier=model if backend_router.is_tier(model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "chat_success",
            model=model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        return ChatResponse(response=response_text)

    except BackendError as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="error",
                duration=duration,
            )

        logger.error("chat_error", model=model, error=str(e))
        raise HTTPException(status_code=502, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        duration = time.monotonic() - start_time
        stats_collector.complete_request(stats, success=False, error=str(e))

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=model,
                status="error",
                duration=duration,
            )

        logger.exception("chat_unexpected_error", model=model)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post(
    "/v1/messages",
    response_model=None,
    responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def messages(
    request: MessagesRequest,
    backend_router: BackendRouter = Depends(get_backend_router),
    stats_collector: StatsCollector = Depends(get_stats_collector),
    retry_handler: RetryHandler = Depends(get_retry_handler),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    rate_limit_enabled: bool = Depends(is_rate_limit_enabled),
    metrics_collector: MetricsCollector | None = Depends(get_metrics_collector),
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
    trace_id: str | None = Depends(get_trace_id),
    n3_route: str | None = Depends(get_n3_route),
) -> dict[str, Any] | JSONResponse | StreamingResponse:
    """Anthropic Messages API-compatible endpoint.

    Accepts an Anthropic Messages request, translates it to Lexora's internal
    OpenAI-compatible format, routes it through the normal backend router (so
    ``model: "naysayer"`` reaches the Gemini naysayer tier and its
    data-governance gate), and translates the response back to the Anthropic
    Messages shape. Errors are returned in the Anthropic ``{"type": "error",
    ...}`` shape so the ``anthropic`` SDK parses them natively.

    Args:
        request: Anthropic Messages API request.
        backend_router: Backend router for model/tier routing.
        stats_collector: Statistics collector.
        retry_handler: Retry handler.
        rate_limiter: Rate limiter.
        rate_limit_enabled: Whether rate limiting is enabled.
        metrics_collector: Prometheus metrics collector.
        cost_tracker: Cost tracker.

    Returns:
        Anthropic Messages response (dict), an Anthropic-shaped error
        (JSONResponse), or a streaming SSE response.
    """
    endpoint = "/v1/messages"
    set_current_trace_id(trace_id)

    req_dict = request.model_dump(exclude_none=True)
    user_id = extract_user_id(req_dict)

    # Rate limiting (Anthropic-shaped 429 so the SDK parses it).
    if rate_limit_enabled:
        effective_user_id = user_id or "anonymous"
        if not rate_limiter.consume(effective_user_id):
            wait_time = rate_limiter.time_until_allowed(effective_user_id)
            if metrics_collector:
                metrics_collector.record_rate_limit_rejection(effective_user_id)
            return JSONResponse(
                status_code=429,
                content=anthropic_error_body(
                    "rate_limit_error",
                    f"Rate limit exceeded. Retry after {wait_time:.1f} seconds.",
                ),
                headers={"Retry-After": str(int(wait_time) + 1)},
            )

    backend = backend_router.get_backend_for_model(request.model)
    resolved_model = backend_router.resolve_model(request.model)

    openai_request = anthropic_to_openai_request(req_dict)
    openai_request["model"] = resolved_model
    backend = _apply_ingress(backend_router, request.model, n3_route, openai_request, backend)

    passthrough = getattr(backend, "error_passthrough", False)

    # Streaming path: pre-flight the backend stream so governance/connection
    # errors surface as proper HTTP status codes before any SSE headers are sent.
    if request.stream:
        openai_request["stream"] = True
        # Registered before the pre-flight (same rule as the OpenAI-family
        # endpoints). This pre-flight runs for *every* backend, not just
        # passthrough ones, so before this change a governance refusal or a
        # plain BackendError on the streaming path was invisible to stats
        # and metrics too — not only the passthrough case the gate named.
        stats = stats_collector.start_request(
            endpoint=endpoint, model=request.model, user_id=user_id
        )
        if metrics_collector:
            metrics_collector.record_request_start(endpoint)
        start_time = time.monotonic()

        # Per-request, never on the backend instance. See the comment on the
        # same line in `chat_completions` above.
        usage_sink = UsageSink()

        # ★ The sink is passed HERE, and unconditionally: this endpoint has
        # no `if passthrough` branch at all -- the flag only picks the error
        # body shape at the `BackendUpstreamError` clause below.
        byte_iter = backend.chat_completions_stream(
            openai_request, usage_sink=usage_sink
        ).__aiter__()
        try:
            first_chunk = await byte_iter.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except GeminiGovernanceError as e:
            _fail_preflight(
                stats_collector,
                stats,
                metrics_collector,
                endpoint,
                request.model,
                start_time,
                e,
            )
            return JSONResponse(
                status_code=400,
                content=anthropic_error_body("invalid_request_error", str(e)),
            )
        except BackendUpstreamError as e:
            # D-4′: passthrough backends forward the upstream status. For an
            # anthropic-shaped body (Fable/Opus decline), reuse it directly
            # — it is already `{"type": "error", "error": {...}}` and the
            # anthropic SDK will parse it natively. For any other body
            # shape carry it inside the endpoint's error envelope so the
            # shape mismatch never becomes data loss.
            _fail_preflight(
                stats_collector,
                stats,
                metrics_collector,
                endpoint,
                request.model,
                start_time,
                e,
            )
            if passthrough:
                logger.warning(
                    "messages_stream_upstream_passthrough",
                    model=request.model,
                    upstream_status=e.status_code,
                )
                content = _anthropic_passthrough_body(e)
                return JSONResponse(
                    status_code=e.status_code,
                    content=content,
                    headers=_passthrough_headers(e),
                )
            logger.error("messages_stream_error", model=request.model, error=str(e))
            return JSONResponse(
                status_code=502,
                content=anthropic_error_body("api_error", str(e)),
            )
        except BackendError as e:
            _fail_preflight(
                stats_collector,
                stats,
                metrics_collector,
                endpoint,
                request.model,
                start_time,
                e,
            )
            logger.error("messages_stream_error", model=request.model, error=str(e))
            return JSONResponse(
                status_code=502,
                content=anthropic_error_body("api_error", str(e)),
            )

        # ★ Last clause on purpose. The three above enumerate exception
        # *classes*; this one carries the invariant itself, so a class
        # nobody listed (a bare `RuntimeError` out of `_map_model` /
        # `_to_anthropic_request` / `_to_gemini_request`, an httpx error
        # it does not wrap, or `asyncio.CancelledError` — which is not an
        # `Exception`) still closes the ledger instead of leaking
        # ACTIVE_REQUESTS. `StopAsyncIteration` is an `Exception`, so the
        # clause above it still wins. `raise` re-raises the original:
        # a cancellation is not turned into an HTTP answer, and an
        # `HTTPException` raised inside a sibling `except` clause does not
        # re-enter this `try`, so the ledger is never closed twice.
        except BaseException as e:
            logger.error(
                "messages_stream_preflight_unhandled",
                model=request.model,
                error=str(e),
                error_type=type(e).__name__,
            )
            _fail_preflight(
                stats_collector,
                stats,
                metrics_collector,
                endpoint,
                request.model,
                start_time,
                e,
            )
            raise

        async def replayed() -> AsyncIterator[bytes]:
            if first_chunk is not None:
                yield first_chunk
            async for chunk in byte_iter:
                yield chunk

        async def stream_generator() -> AsyncIterator[bytes]:
            # ★ Before the `try`, and set where the body already marks
            # success. See the identical pair in `chat_completions` above.
            completed_normally = False
            try:
                async for event in anthropic_stream_from_openai(
                    replayed(), request.model
                ):
                    yield event
                completed_normally = True
                stats_collector.complete_request(stats, success=True)
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="success",
                        duration=time.monotonic() - start_time,
                        streaming=True,
                    )
            except Exception as e:  # noqa: BLE001
                stats_collector.complete_request(stats, success=False, error=str(e))
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=time.monotonic() - start_time,
                        streaming=True,
                    )
                logger.exception("messages_stream_unexpected_error", model=request.model)
                raise
            # ★ Last clause on purpose: the mid-stream half of the
            # ACTIVE_REQUESTS invariant. See the same clause in
            # `chat_completions` above for why.
            except BaseException as e:
                stats_collector.complete_request(stats, success=False, error=str(e))
                if metrics_collector:
                    metrics_collector.record_request_end(
                        endpoint=endpoint,
                        model=request.model,
                        status="error",
                        duration=time.monotonic() - start_time,
                        streaming=True,
                    )
                logger.error(
                    "messages_stream_unhandled",
                    model=request.model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
            # ★ `finally`, not a third `except`: the ledger half of the same
            # every-exit rule. See the identical clause in `chat_completions`
            # above. `user_id` comes from `extract_user_id`, matching this
            # endpoint's own non-streaming record site rather than the
            # OpenAI-family `request.user`.
            #
            # The sink is filled by the OpenAI-format backend stream, upstream
            # of `anthropic_stream_from_openai`. It is NOT read back out of the
            # Anthropic events this endpoint emits: those carry
            # `usage: {input_tokens: 0, output_tokens: 0}` by construction
            # (`anthropic_compat.py`), which is a separate, already-recorded
            # gap and not a source of truth for billing.
            finally:
                if cost_tracker and _should_record(
                    usage_sink.prompt_tokens, usage_sink.completion_tokens
                ):
                    cost_tracker.record(
                        model=resolved_model,
                        endpoint=endpoint,
                        tokens_input=usage_sink.prompt_tokens,
                        tokens_output=usage_sink.completion_tokens,
                        backend=backend_router.get_backend_name_for_model(
                            request.model
                        ),
                        user_id=user_id,
                        duration=time.monotonic() - start_time,
                        tier=(
                            request.model
                            if backend_router.is_tier(request.model)
                            else None
                        ),
                        trace_id=trace_id,
                        **_ledger_token_extras(usage_sink),
                    )
                # ★ The observable half of the same `finally`. See the
                # identical call in `chat_completions` above, and
                # `_record_missing_stream_usage` for the predicate.
                _record_missing_stream_usage(
                    backend=backend,
                    usage_sink=usage_sink,
                    completed_normally=completed_normally,
                    endpoint=endpoint,
                    backend_name=backend_router.get_backend_name_for_model(
                        request.model
                    ),
                )

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming path.
    stats = stats_collector.start_request(
        endpoint=endpoint, model=request.model, user_id=user_id
    )
    start_time = time.monotonic()
    if metrics_collector:
        metrics_collector.record_request_start(endpoint)

    try:

        async def do_request() -> dict[str, Any]:
            return await backend.chat_completions(openai_request)

        # D-4′: passthrough backends must not retry billed classes on
        # /v1/messages either — the retry policy is a property of the
        # tier/backend, not of the endpoint.
        retryable = () if passthrough else None
        response, retries = await retry_handler.execute(
            do_request, retryable_exceptions=retryable
        )

        anthropic_response = openai_to_anthropic_response(response, request.model)

        usage = response.get("usage", {})
        tokens_input = usage.get("prompt_tokens", 0)
        tokens_output = usage.get("completion_tokens", 0)
        duration = time.monotonic() - start_time

        stats_collector.complete_request(
            stats,
            success=True,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )

        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="success",
                duration=duration,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                retries=retries,
            )

        if cost_tracker and _should_record(tokens_input, tokens_output):
            cost_tracker.record(
                model=resolved_model,
                endpoint=endpoint,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                backend=backend_router.get_backend_name_for_model(request.model),
                user_id=user_id,
                duration=duration,
                tier=request.model if backend_router.is_tier(request.model) else None,
                trace_id=trace_id,
                **_ledger_token_extras(usage),
            )

        logger.info(
            "messages_success",
            model=request.model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retries=retries,
        )
        return anthropic_response

    except GeminiGovernanceError as e:
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=time.monotonic() - start_time,
            )
        logger.warning("messages_governance_refused", model=request.model, error=str(e))
        return JSONResponse(
            status_code=400,
            content=anthropic_error_body("invalid_request_error", str(e)),
        )
    except BackendUpstreamError as e:
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=time.monotonic() - start_time,
            )
        if passthrough:
            logger.warning(
                "messages_upstream_passthrough",
                model=request.model,
                upstream_status=e.status_code,
            )
            content = _anthropic_passthrough_body(e)
            return JSONResponse(
                status_code=e.status_code,
                content=content,
                headers=_passthrough_headers(e),
            )
        logger.error("messages_error", model=request.model, error=str(e))
        return JSONResponse(
            status_code=502,
            content=anthropic_error_body("api_error", str(e)),
        )
    except BackendError as e:
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=time.monotonic() - start_time,
            )
        logger.error("messages_error", model=request.model, error=str(e))
        return JSONResponse(
            status_code=502,
            content=anthropic_error_body("api_error", str(e)),
        )
    except Exception as e:
        stats_collector.complete_request(stats, success=False, error=str(e))
        if metrics_collector:
            metrics_collector.record_request_end(
                endpoint=endpoint,
                model=request.model,
                status="error",
                duration=time.monotonic() - start_time,
            )
        logger.exception("messages_unexpected_error", model=request.model)
        return JSONResponse(
            status_code=500,
            content=anthropic_error_body("api_error", str(e)),
        )


# --- Cost tracking endpoints ---


@router.get("/stats/costs")
async def get_costs(
    period: str = "today",
    model: str | None = None,
    user_id: str | None = None,
    backend: str | None = None,
    tier: str | None = None,
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
) -> dict[str, Any]:
    """Get aggregated API costs.

    Args:
        period: "today", "month", "all", or ISO date "YYYY-MM-DD".
        model: Filter by resolved model name (concrete upstream ID).
        user_id: Filter by user.
        backend: Filter by backend name.
        tier: Filter by tier alias (``frontier``, ``naysayer``, ...). Since
            2026-08-31 the ledger stores tier aliases in a dedicated
            column, so ``?model=frontier`` no longer matches; use
            ``?tier=frontier`` instead. Requests sent as concrete model
            IDs are never matched by a tier filter.

    Returns:
        Aggregated cost data with summary, per-model breakdown, per-tier
        breakdown, daily totals, and any models seen without a known price.
    """
    if cost_tracker is None:
        raise HTTPException(status_code=503, detail="Cost tracking not available")
    return cost_tracker.get_costs(
        period=period, model=model, user_id=user_id, backend=backend, tier=tier
    )


@router.get("/stats/costs/recent")
async def get_recent_costs(
    limit: int = 50,
    trace_id: str | None = None,
    cost_tracker: CostTracker | None = Depends(get_cost_tracker),
) -> list[dict[str, Any]]:
    """Get recent request cost records.

    Args:
        limit: Maximum number of records to return.
        trace_id: Only rows recorded under this ``X-Mindwire-Trace`` value
            (exact match). A value that is not a canonical ULID is answered
            with 422 rather than ignored: returning unfiltered rows would be
            the "the gateway did not apply the filter" failure mindwire's
            attestation exists to catch (T-cost-row-trace-id msg-627 §2c).

    Returns:
        List of recent request cost records.
    """
    if trace_id is not None and parse_trace_id(trace_id) is None:
        raise HTTPException(
            status_code=422, detail="trace_id must be a canonical ULID"
        )
    if cost_tracker is None:
        raise HTTPException(status_code=503, detail="Cost tracking not available")
    return cost_tracker.get_recent(limit=limit, trace_id=trace_id)
