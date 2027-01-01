"""Cost tracking service for Lexora.

Records per-request token usage and costs, with SQLite persistence
and aggregation queries for daily/monthly cost reports.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lexora.backends.answer_route import SUBSCRIPTION_ANSWERS, current_answer_route, served_backend
from lexora.ingress.context import current_redaction_extent, current_redactions
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

# Default pricing per million tokens (USD).
#
# Keys are concrete upstream model IDs, never tier aliases. The cost tracker
# receives the resolved model (via ``BackendRouter.resolve_model``) at record
# time so that an env override — e.g. ``LEXORA_FRONTIER_MODEL`` swapping
# Fable 5 for Opus 5 — changes the pricing lookup automatically and does not
# leave the ledger stuck on the old price.
#
# Prices with citations:
#   - Anthropic Claude Sonnet 4 / Opus 4: anthropic.com/pricing (accessed
#     2026-08 via config baseline)
#   - Google Gemini 2.5 Flash: ai.google.dev/gemini-api/docs/pricing
#   - Local vLLM (``Qwen3-32B``, ``Qwen3.8-27B``): 0.0 because the marginal
#     cost is our own electricity, and the ledger treats "no vendor charge"
#     as literally zero — distinguished from "we do not know" by the
#     ``pricing_known`` column that ``record`` writes.
#
# Shape of one entry (T-ledger-gemini-thinking-tokens D-2, 2026-09-23):
#
#     {"input": float, "output": float,
#      "cached_input": float,                       # optional
#      "tiers": [{"above_prompt_tokens": int,       # optional
#                 "input": float, "output": float,
#                 "cached_input": float}, ...]}
#
# A plain {input, output} pair -- every entry that existed before -- is still
# a complete entry and prices exactly as it did. A tier applies when the
# request's prompt tokens are strictly ABOVE its `above_prompt_tokens`. The
# prompt count is the one the backend reported as `prompt_tokens`; for Gemini
# (`promptTokenCount`) that already includes the cached part. When
# `cached_input` is absent, cached tokens are charged at `input`, which is the
# pre-D-2 arithmetic.
ModelPricing = dict[str, Any]

DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Anthropic — Claude 4 series (Sonnet / Opus, per anthropic.com/pricing)
    "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
    "claude-opus-4-20250514": {"input": 15.0, "output": 75.0},
    # Claude 5 series. Added 2026-09-01 with the real model ID and the real
    # base per-MTok rates, read that day from
    # https://platform.claude.com/docs/en/about-claude/pricing — which is what
    # the previous note here asked for before anything was written down. The
    # placeholder ID `claude-fable-5-20260101` is NOT listed and must not be:
    # it never existed upstream, and pricing an ID that cannot be billed is
    # the invented-price failure this table exists to avoid.
    #
    # These are the *base* input/output rates. This table is a flat
    # {input, output} pair per model, so it cannot express the modifiers
    # Anthropic applies on top: prompt-cache writes (1.25x / 2x) and reads
    # (0.1x), the Batch API's 50% discount, and the 1.1x `inference_geo: us`
    # multiplier. Lexora sends none of those today (no cache_control, no
    # batch, no inference_geo), so base rates are exact for what it actually
    # issues. If any of them is ever used, this table starts under-reporting
    # and the schema — not just the numbers — has to change.
    "claude-fable-5": {"input": 10.0, "output": 50.0},
    # Fable 5.1 / 5.2. Added 2026-11-20 (T-frontier-tier-to-fable-5-2), base
    # rates read that day from the same pricing page ("Claude Fable 5.2 ...
    # $8 / MTok, $40 / MTok"; "Claude Fable 5.1 $10 / MTok, $50 / MTok") and
    # restated in the Fable 5.2 migration guide ("$8 USD per million input
    # tokens and $40 USD per million output tokens, compared with $10 USD and
    # $50 USD on Claude Fable 5.1"). 5.2 is the frontier default; 5.1 is
    # listed so an env roll-back (LEXORA_FRONTIER_MODEL=claude-fable-5-1)
    # does not produce pricing_known=0 rows. Same base-rate caveats as above.
    "claude-fable-5-1": {"input": 10.0, "output": 50.0},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0},
    "claude-opus-5": {"input": 5.0, "output": 25.0},
    # Gemini 3.1 Pro (the naysayer tier). Added 2026-09-23
    # (T-ledger-gemini-thinking-tokens D-2, msg-335 / msg-341).
    # read 2026-09-23 from ai.google.dev/gemini-api/docs/pricing (Standard);
    # boundary 200,000 (`<=` lower tier). The page text, as quoted on the
    # thread (msg-335), per 1M tokens:
    #   Input:           "$2.00, prompts <= 200k tokens" / "$4.00, prompts > 200k tokens"
    #   Output:          "$12.00, prompts <= 200k tokens" / "$18.00, prompts > 200k"
    #                    (thinking tokens included -- charged at the output rate)
    #   Context caching: "$0.20, prompts <= 200k tokens" / "$0.40, prompts > 200k"
    # `above_prompt_tokens: 200_000` means the upper tier applies only when
    # prompt tokens are strictly above 200,000, i.e. exactly 200,000 is the
    # lower tier -- matching the page's `<=` / `>`. Cache storage
    # ($4.50/MTok/hour) is not modelled: Lexora rejects explicit
    # `cachedContent` requests, so no storage is ever billed through it.
    # Standard tier only; Batch / Flex / Priority rates differ and are not
    # what the naysayer calls today.
    "gemini-3.1-pro-preview": {
        "input": 2.00,
        "output": 12.00,
        "cached_input": 0.20,
        "tiers": [
            {
                "above_prompt_tokens": 200_000,
                "input": 4.00,
                "output": 18.00,
                "cached_input": 0.40,
            },
        ],
    },
    #
    # NOTE: `claude-code-opus` / `claude-code-sonnet` are absent, and not by
    # oversight. They are not upstream model IDs: `config/lexora_config.yaml`
    # binds them to the `claude_code` backend, which runs the Claude Code CLI
    # as a subprocess (`claude -p --model opus|sonnet`, see
    # `backends/claude_code.py`) instead of issuing a metered HTTP request.
    # Until 2026-09-06 this table listed them at Anthropic's per-MTok API
    # rates, which wrote a non-zero cost and `pricing_known=1` onto every such
    # row. Three things measured 2026-09-06 against Claude Code CLI 2.1.263,
    # each of which alone makes a flat per-MTok pair wrong here:
    #   - `claude-code-opus` / `claude-code-sonnet` are Lexora-local names.
    #     `--model sonnet` was served by `claude-sonnet-5` and, in the same
    #     invocation, `claude-haiku-4-5-20251001` (the result JSON's
    #     `modelUsage` names both). One request is not one upstream model, so
    #     there is no single ID whose published rate would apply.
    #   - The `usage.input_tokens` that `backends/claude_code.py` reads was 2
    #     on a request whose `cache_creation_input_tokens` was 26,435 and
    #     `cache_read_input_tokens` 23,732. Whatever rate this table held, it
    #     was multiplied by a number that does not measure the input.
    #   - On the host measured, the CLI authenticates as a subscription seat
    #     (`~/.claude.json` `oauthAccount.billingType = "stripe_subscription"`,
    #     `organizationType = "claude_max"`, no `ANTHROPIC_API_KEY` and no
    #     `ANTHROPIC_AUTH_TOKEN` in the environment). A seat is not a
    #     per-request meter. That same record carries
    #     `hasExtraUsageEnabled = true`, so usage past the plan allowance can
    #     still be charged — but that is a plan-level overage, not a per-MTok
    #     rate attributable to one request, so it is not what this table
    #     computes either. Auth mode is per-host state and a deployment could
    #     hold an API key instead; that is why this point is listed third
    #     rather than first — the two above hold either way.
    # Absent from the table these two land at cost 0.0 with `pricing_known=0`,
    # i.e. "we cannot say what this was billed", which is what the ledger can
    # defend. Filling them in needs all three to change: metered billing, a
    # stable upstream model ID, and a token count that measures the input.
    # OpenAI
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    # Google
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    # Local (free)
    "Qwen3-32B": {"input": 0.0, "output": 0.0},
    "Qwen3.8-27B": {"input": 0.0, "output": 0.0},
}


class CostTracker:
    """Tracks API costs with SQLite persistence.

    Args:
        db_path: Path to SQLite database file.
        pricing: Model pricing overrides (per million tokens).
    """

    def __init__(
        self,
        db_path: str | Path = "data/costs.db",
        pricing: dict[str, ModelPricing] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.pricing = {**DEFAULT_PRICING, **(pricing or {})}
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database, create tables, and run idempotent migrations.

        Two columns are added by migration rather than baked into ``CREATE
        TABLE``:

        - ``tier``: the caller-facing tier name (``frontier``, ``naysayer``,
          ...) when the request was routed by tier, else NULL. Storing this
          at record time avoids fragile reverse-mapping later: tier
          configuration can change (a tier can point at a different backend
          tomorrow) but the ledger row records what actually happened.
        - ``pricing_known``: 1 if the resolved model was in the pricing
          table, 0 if it was not (i.e. cost 0.0 is "no vendor charge"),
          NULL for rows written before this migration ran. NULL means "the
          column did not exist when this row was written" — not "unknown
          at the time".

        The DB migration is guarded by ``PRAGMA table_info`` so a DB opened
        twice does not fail; existing rows are preserved with NULL in the
        new columns, which is the honest value for "did not record this".

        - ``tokens_thinking`` / ``tokens_cached_input`` (2026-09-23,
          T-ledger-gemini-thinking-tokens D-1): Gemini's
          ``thoughtsTokenCount`` and ``cachedContentTokenCount``. NULL means
          "this backend does not measure this value": every non-Gemini
          backend, and every row written before the migration. A Gemini row
          always carries integers, 0 when the upstream omitted the key.
          ``tokens_output`` keeps its meaning (``candidatesTokenCount``,
          which EXCLUDES thinking) and ``tokens_input`` keeps its meaning
          (``promptTokenCount``, which INCLUDES the cached part).

        No exception is swallowed here: if an ``ALTER`` fails, construction
        fails. That is safe because Lexora runs ONE worker process
        (``main.py`` passes no ``workers`` to ``uvicorn.run``) and this runs
        once, inside ``lifespan``, before the first request. Lifespan runs
        per worker process, so if workers are ever raised above one this
        migration must move to ``main()`` before ``uvicorn.run``: two workers
        would both read "column missing" and the second ``ALTER`` would fail
        on ``duplicate column name``.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS request_costs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model TEXT NOT NULL,
                    backend TEXT,
                    endpoint TEXT NOT NULL,
                    user_id TEXT,
                    tokens_input INTEGER NOT NULL DEFAULT 0,
                    tokens_output INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    duration_seconds REAL,
                    success INTEGER NOT NULL DEFAULT 1
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_costs_timestamp
                ON request_costs(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_costs_model
                ON request_costs(model)
            """)
            # Idempotent migrations (2026-08-31, T-frontier-tier D-6b/D-6c).
            # Existing installs have `model` populated with whatever the
            # caller sent (tier name OR concrete model ID). New writes put
            # only the resolved model ID in `model` and stash the tier name
            # in the new `tier` column. That is a behaviour change for
            # `?model=frontier` filtering (documented in the tier table),
            # but it removes the ambiguity that made costs unqueryable per
            # concrete model when the caller used a tier alias.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(request_costs)")}
            if "tier" not in cols:
                conn.execute("ALTER TABLE request_costs ADD COLUMN tier TEXT")
            if "pricing_known" not in cols:
                conn.execute(
                    "ALTER TABLE request_costs ADD COLUMN pricing_known INTEGER"
                )
            if "tokens_thinking" not in cols:
                conn.execute(
                    "ALTER TABLE request_costs ADD COLUMN tokens_thinking INTEGER"
                )
            if "tokens_cached_input" not in cols:
                conn.execute(
                    "ALTER TABLE request_costs ADD COLUMN tokens_cached_input INTEGER"
                )
            # T-naysayer-codex-backend msg-448 B-2: the route a `type:
            # fallback` backend took -- `codex` / `gemini-fallback` /
            # `codex-shadow`; NULL for every other row, old rows included.
            # `backend` alone cannot tell the primary Gemini from the
            # fallback Gemini, hence a column of its own.
            if "answered_by" not in cols:
                conn.execute("ALTER TABLE request_costs ADD COLUMN answered_by TEXT")
            # T-cost-row-trace-id: the `X-Mindwire-Trace` ULID of the request
            # (see `services/trace.py`). NULL when the caller sent none or an
            # invalid one, and for every row written before this migration.
            if "trace_id" not in cols:
                conn.execute("ALTER TABLE request_costs ADD COLUMN trace_id TEXT")
            # ADR-14 §7.3 記録 (T-naysayer-codex-backend msg-800 §6): what the
            # ingress redacted, as ``kind:count,...`` sorted by kind -- counts
            # only, never the text. NULL when nothing was redacted, when the
            # tier has ``redact: false``, and for every older row. Add-only.
            if "redactions" not in cols:
                conn.execute("ALTER TABLE request_costs ADD COLUMN redactions TEXT")
            # msg-898 P-4: how much the ingress replaced, as
            # ``kind:lines/chars,...`` plus ``pem_unclosed:<n>`` -- sizes only,
            # never the text. NULL exactly where ``redactions`` is. Add-only.
            if "redaction_extent" not in cols:
                conn.execute("ALTER TABLE request_costs ADD COLUMN redaction_extent TEXT")
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_costs_trace_id
                   ON request_costs(trace_id)"""
            )
            # B-5: one row per shadow comparison. No prompt, no answer text.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    tier TEXT,
                    gemini_verdict TEXT NOT NULL,
                    codex_verdict TEXT NOT NULL,
                    codex_reason TEXT,
                    gemini_seconds REAL,
                    codex_seconds REAL
                )
            """)
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_costs_tier
                   ON request_costs(tier)"""
            )

    def calculate_cost(
        self,
        model: str,
        tokens_input: int,
        tokens_output: int,
        tokens_thinking: int | None = None,
        tokens_cached_input: int | None = None,
    ) -> tuple[float, bool]:
        """Calculate cost for a request.

        .. note::

            **Signature change (2026-08-31, T-frontier-tier D-6c).** This
            method now returns ``tuple[float, bool]`` instead of ``float``;
            the second element is ``pricing_known``. The change is required
            for D-6c to distinguish "no vendor charge" (local vLLM at 0.0)
            from "we do not have a price for this model" (silent 0.0 was
            the pre-fix failure mode). Every in-tree caller was updated in
            the same commit; grep for ``calculate_cost`` before rebasing
            any external consumer.

        The formula (T-ledger-gemini-thinking-tokens D-2)::

            (input - cached) * in + cached * cache_in + (output + thinking) * out

        ``tokens_input`` already includes the cached part (Gemini's
        ``promptTokenCount``), so cached tokens are *moved* from the input
        rate to the cache rate, never added on top. ``tokens_output``
        excludes thinking (Gemini's ``candidatesTokenCount``), so thinking is
        added at the output rate. The rate tier is chosen from
        ``tokens_input``: the full prompt, cached part included.

        With ``tokens_thinking`` and ``tokens_cached_input`` both None and an
        entry without ``tiers``, the result is identical to the pre-D-2
        ``input * in + output * out``.

        Args:
            model: Resolved (concrete) model name — never a tier alias.
            tokens_input: Number of input tokens (cached part included).
            tokens_output: Number of output tokens (thinking excluded).
            tokens_thinking: Thinking tokens, or None if not measured.
            tokens_cached_input: Cached input tokens (a subset of
                ``tokens_input``), or None if not measured.

        Returns:
            Tuple of (cost in USD, ``pricing_known`` flag). ``pricing_known``
            is False when ``model`` is absent from ``self.pricing``; the
            caller records both, so a subsequent audit can tell a free local
            model from an unpriced one.
        """
        entry = self.pricing.get(model)
        if entry is None:
            return 0.0, False
        rates = self._rates_for(entry, tokens_input)
        in_rate = rates["input"]
        out_rate = rates["output"]
        cache_rate = rates.get("cached_input", in_rate)

        cached = tokens_cached_input or 0
        thinking = tokens_thinking or 0
        input_cost = ((tokens_input - cached) / 1_000_000) * in_rate
        cached_cost = (cached / 1_000_000) * cache_rate
        output_cost = ((tokens_output + thinking) / 1_000_000) * out_rate
        return round(input_cost + cached_cost + output_cost, 8), True

    @staticmethod
    def _rates_for(entry: ModelPricing, prompt_tokens: int) -> ModelPricing:
        """Pick the rate set that applies to a prompt of ``prompt_tokens``.

        The base rates apply unless some tier's ``above_prompt_tokens`` is
        strictly below ``prompt_tokens``; among those the highest threshold
        wins, so list order in the table does not matter. Each tier is a
        complete rate set: a tier without ``cached_input`` falls back to its
        OWN ``input``, not to the base entry's cache rate.
        """
        chosen: ModelPricing = entry
        best: int | None = None
        for tier in entry.get("tiers") or []:
            threshold = int(tier["above_prompt_tokens"])
            if prompt_tokens > threshold and (best is None or threshold > best):
                chosen, best = tier, threshold
        return chosen

    def record(
        self,
        model: str,
        endpoint: str,
        tokens_input: int,
        tokens_output: int,
        backend: str | None = None,
        user_id: str | None = None,
        duration: float | None = None,
        success: bool = True,
        tier: str | None = None,
        tokens_thinking: int | None = None,
        tokens_cached_input: int | None = None,
        trace_id: str | None = None,
    ) -> float:
        """Record a request's cost.

        **Answer route (T-naysayer-codex-backend B-2).** When a ``type:
        fallback`` backend served the request it has stamped an
        ``AnswerRoute`` into ``backends.answer_route``; it then overrides
        ``backend`` (the backend that actually answered, not the wrapper),
        ``model`` (codex serves its own model) and fills ``answered_by``. A
        codex answer (``codex`` / ``codex-shadow``) is written at
        ``cost_usd=0`` with ``pricing_known=1``: it is billed by the
        subscription, so 0 is a known price, not a missing one. See that
        module's docstring for why the context variable is safe here.

        The caller is expected to pass the *resolved* model ID in ``model``
        (i.e. ``BackendRouter.resolve_model(requested)``) and the caller's
        tier name in ``tier`` when the request was routed by tier. Callers
        that already have a concrete model in hand pass ``tier=None``.

        Args:
            model: Resolved concrete model name (never a tier alias).
            endpoint: API endpoint.
            tokens_input: Number of input tokens.
            tokens_output: Number of output tokens.
            backend: Backend name.
            user_id: User identifier.
            duration: Request duration in seconds.
            success: Whether the request succeeded.
            tier: Tier alias the caller used, if any (``frontier``,
                ``naysayer``, ...). None when the request specified a
                concrete model directly.
            tokens_thinking: Thinking tokens, NOT included in
                ``tokens_output``. None when the backend does not measure
                them; stored as NULL.
            tokens_cached_input: Cached input tokens, a subset of
                ``tokens_input``. None when not measured; stored as NULL.
            trace_id: The validated ``X-Mindwire-Trace`` value of the
                request (``services.trace.parse_trace_id``), or None.

        Returns:
            Calculated cost in USD.
        """
        route = current_answer_route()
        answered_by: str | None = None
        # One function names the serving backend for the ledger and for the
        # chat-completions response (T-chat-completions-reports-serving-backend).
        backend = served_backend(backend)
        if route is not None:
            model = route.model or model
            answered_by = route.answered_by
        if answered_by in SUBSCRIPTION_ANSWERS:
            cost, pricing_known = 0.0, True
        else:
            cost, pricing_known = self.calculate_cost(
                model,
                tokens_input,
                tokens_output,
                tokens_thinking=tokens_thinking,
                tokens_cached_input=tokens_cached_input,
            )
        if not pricing_known:
            # Best-effort warn. The `record` path is deliberately
            # exception-swallowing (see the except below) so accounting
            # never turns a 200 into a 500; the log line is the durable
            # signal alongside the `pricing_known=0` column write.
            logger.warning(
                "cost_pricing_unknown",
                model=model,
                tier=tier,
                backend=backend,
                endpoint=endpoint,
            )
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO request_costs
                       (timestamp, model, backend, endpoint, user_id,
                        tokens_input, tokens_output, cost_usd,
                        duration_seconds, success, tier, pricing_known,
                        tokens_thinking, tokens_cached_input, answered_by,
                        trace_id, redactions, redaction_extent)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        timestamp,
                        model,
                        backend,
                        endpoint,
                        user_id,
                        tokens_input,
                        tokens_output,
                        cost,
                        duration,
                        1 if success else 0,
                        tier,
                        1 if pricing_known else 0,
                        tokens_thinking,
                        tokens_cached_input,
                        answered_by,
                        trace_id,
                        current_redactions(),
                        current_redaction_extent(),
                    ),
                )
        except Exception:
            logger.exception("cost_record_failed", model=model)

        return cost

    # ---- T-naysayer-codex-backend B-3 / B-5 --------------------------------

    def fallback_totals(self, since: datetime) -> tuple[int, float]:
        """Gemini-fallback calls and their cost since ``since`` (B-3).

        Counted from the ledger rather than kept as a counter, so the
        notification, the status endpoint and ``/stats/costs`` cannot
        disagree (Principle 2). Raises ``sqlite3.Error`` to the caller.
        """
        with sqlite3.connect(self.db_path) as conn:
            count, cost = conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(cost_usd), 0.0) FROM request_costs
                   WHERE answered_by = 'gemini-fallback' AND timestamp >= ?""",
                (since.astimezone(timezone.utc).isoformat(),),
            ).fetchone()
        return int(count), float(cost)

    def record_shadow_comparison(
        self,
        *,
        tier: str | None,
        gemini_verdict: str,
        codex_verdict: str,
        codex_reason: str | None,
        gemini_seconds: float | None,
        codex_seconds: float | None,
    ) -> None:
        """One B-5 comparison row. Verdicts and timings only, never text."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO shadow_comparisons
                   (timestamp, tier, gemini_verdict, codex_verdict, codex_reason,
                    gemini_seconds, codex_seconds)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    tier,
                    gemini_verdict,
                    codex_verdict,
                    codex_reason,
                    gemini_seconds,
                    codex_seconds,
                ),
            )

    def shadow_comparisons(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM shadow_comparisons ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def get_costs(
        self,
        period: str = "today",
        model: str | None = None,
        user_id: str | None = None,
        backend: str | None = None,
        tier: str | None = None,
    ) -> dict[str, Any]:
        """Get aggregated costs.

        Args:
            period: "today", "month", "all", or ISO date "YYYY-MM-DD".
            model: Filter by resolved model name.
            user_id: Filter by user.
            backend: Filter by backend.
            tier: Filter by tier alias (``frontier``, ``naysayer``, ...).
                Only matches rows recorded via a tier — a request sent as a
                concrete model does not match a tier filter even if that
                tier happens to point at the same model.

        Returns:
            Aggregated cost data.
        """
        now = datetime.now(timezone.utc)

        if period == "today":
            date_filter = now.strftime("%Y-%m-%d")
            where = "timestamp >= ?"
            params: list[Any] = [date_filter]
        elif period == "month":
            date_filter = now.strftime("%Y-%m")
            where = "timestamp >= ?"
            params = [date_filter + "-01"]
        elif period == "all":
            where = "1=1"
            params = []
        else:
            # Assume ISO date
            where = "timestamp >= ? AND timestamp < date(?, '+1 day')"
            params = [period, period]

        if model:
            where += " AND model = ?"
            params.append(model)
        if user_id:
            where += " AND user_id = ?"
            params.append(user_id)
        if backend:
            where += " AND backend = ?"
            params.append(backend)
        if tier:
            where += " AND tier = ?"
            params.append(tier)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            # Total
            row = conn.execute(
                f"""SELECT
                    COUNT(*) as total_requests,
                    COALESCE(SUM(tokens_input), 0) as total_tokens_input,
                    COALESCE(SUM(tokens_output), 0) as total_tokens_output,
                    COALESCE(SUM(tokens_thinking), 0) as total_tokens_thinking,
                    COALESCE(SUM(tokens_cached_input), 0) as total_tokens_cached_input,
                    COALESCE(SUM(cost_usd), 0.0) as total_cost_usd,
                    COALESCE(SUM(CASE WHEN success=1 THEN 1 ELSE 0 END), 0) as successful_requests,
                    COALESCE(SUM(CASE WHEN pricing_known=0 THEN 1 ELSE 0 END), 0) as unpriced_requests
                FROM request_costs WHERE {where}""",
                params,
            ).fetchone()

            summary = dict(row) if row else {}

            # Per model
            by_model = conn.execute(
                f"""SELECT
                    model,
                    COUNT(*) as requests,
                    COALESCE(SUM(tokens_input), 0) as tokens_input,
                    COALESCE(SUM(tokens_output), 0) as tokens_output,
                    COALESCE(SUM(cost_usd), 0.0) as cost_usd
                FROM request_costs WHERE {where}
                GROUP BY model ORDER BY cost_usd DESC""",
                params,
            ).fetchall()

            # Per tier (tier IS NOT NULL, so requests sent by concrete model
            # ID and pre-migration rows are excluded — the intent of `by_tier`
            # is "what did we spend routing by tier alias", and NULL is not
            # a tier).
            by_tier = conn.execute(
                f"""SELECT
                    tier,
                    COUNT(*) as requests,
                    COALESCE(SUM(tokens_input), 0) as tokens_input,
                    COALESCE(SUM(tokens_output), 0) as tokens_output,
                    COALESCE(SUM(cost_usd), 0.0) as cost_usd
                FROM request_costs WHERE {where} AND tier IS NOT NULL
                GROUP BY tier ORDER BY cost_usd DESC""",
                params,
            ).fetchall()

            # Per day (last 30 days)
            daily = conn.execute(
                f"""SELECT
                    date(timestamp) as date,
                    COUNT(*) as requests,
                    COALESCE(SUM(cost_usd), 0.0) as cost_usd
                FROM request_costs WHERE {where}
                GROUP BY date(timestamp) ORDER BY date DESC LIMIT 30""",
                params,
            ).fetchall()

            # Which models are being recorded without a known price?
            # Deliberately not derived from the current `self.pricing` at
            # read time: if a price is added later, the historical cost
            # column stays 0.0 and would misrepresent the row as "priced,
            # cost zero". Recording `pricing_known` at write time keeps
            # the two apart forever.
            unpriced_rows = conn.execute(
                f"""SELECT DISTINCT model
                    FROM request_costs
                    WHERE {where} AND pricing_known = 0""",
                params,
            ).fetchall()
            unpriced_models = [r["model"] for r in unpriced_rows]

        return {
            "period": period,
            "filters": {
                "model": model,
                "user_id": user_id,
                "backend": backend,
                "tier": tier,
            },
            "summary": summary,
            "by_model": [dict(r) for r in by_model],
            "by_tier": [dict(r) for r in by_tier],
            "daily": [dict(r) for r in daily],
            "unpriced_models": unpriced_models,
            "pricing": self.pricing,
        }

    def get_recent(
        self, limit: int = 50, trace_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Get recent request records.

        Args:
            limit: Maximum number of records.
            trace_id: When given, only rows whose ``trace_id`` equals it
                exactly. None returns every row, as before.

        Returns:
            List of recent request records.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if trace_id is None:
                rows = conn.execute(
                    """SELECT * FROM request_costs
                       ORDER BY id DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM request_costs WHERE trace_id = ?
                       ORDER BY id DESC LIMIT ?""",
                    (trace_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]
