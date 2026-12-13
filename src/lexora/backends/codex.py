"""Codex CLI backend (``codex exec``) for the naysayer tier.

T-naysayer-codex-backend, msg-294 PR-1 (the design Einstein approved in
msg-293). Runs ``codex exec`` non-interactively, read-only, under bubblewrap,
and returns the CLI's final message as an OpenAI-shaped completion. Both
Lexora entry points (``/v1/chat/completions`` and ``/v1/messages``, which
``api/anthropic_compat.py`` converts to the same chat call) land here.

Safety structure, in the order a request meets it:

1. **Verification gate (D-1a')** -- ``_ensure_verified``. Every public
   method runs it before any subprocess is started. It opens only when the
   latest ``codex_verification`` record for this backend is ``pass`` and was
   taken against the same ``codex --version`` and the same config hash
   (``config_hash``) as now, and no runtime tool-use violation has been
   latched since. Otherwise ``CodexNotVerifiedError``. The gate has no
   config switch. The only ungated entry is ``_run_unverified``; it builds
   its own fixed prompt from a hex nonce and only talks to a loopback mock
   provider, both enforced inside the backend (msg-541), and its only
   caller is ``lexora/tools/verify_codex.py`` (pinned by a test).
2. **Input gate** -- non-text content blocks, ``tools`` / ``functions`` and
   tool-role messages are refused (``CodexUnsupportedInputError``).
3. **Blast radius (D-1e)** -- ``_wrap``: bwrap with ``/home`` covered by a
   tmpfs, only the dedicated ``CODEX_HOME`` bound, ``/usr`` read-only, and an
   environment built from an allow-list (``PATH``, ``HOME``, ``CODEX_HOME``,
   locale).
4. **Runtime detection (D-1c)** -- any tool-execution or unrecognised event
   in the ``--json`` stream (``classify_events``, pure) discards the answer,
   latches a global violation in the state DB and raises
   ``CodexToolUseViolation``. Only ``_run_gated`` writes the latch. Release:
   a human clears each violation with ``verify_codex --clear-violation``,
   THEN ``verify_codex`` must pass again (msg-317).
5. **Data controls (A-15-2b, msg-535)** -- ``codex_availability`` also
   closes (``data_controls_unverified``) unless a human recorded, less
   than ``DATA_CONTROLS_TTL`` (365 days) ago, that the ChatGPT account does not train on our
   prompts (``codex_data_controls.py``). No record = closed.
6. **Unverifiable runs (D-1d, msg-394/396)** -- a run whose ``--json``
   stream was cut short cannot show that no tool ran, so it latches too:
   timeout (``aborted:timeout``), cancellation after the spawn
   (``aborted:cancelled``), death by signal (``aborted:signal``) and a
   stream with no terminal event (``aborted:no_terminal:<class>``). The only
   no-terminal runs that do NOT latch are a usage-window exhaustion or a
   sandbox launch failure with a non-zero exit and no tool/UNKNOWN event (a
   launch failure additionally with no event at all) -- see
   ``run_verdict``. ``_execute`` kills the process on ANY exception,
   cancellation included, so no orphan keeps running tools.

Wire-format facts marked **ASSUMED** below (event names, error wording) were
not measured: no Codex login exists yet (msg-269). They are to be re-verified
after ``codex login --device-auth`` on sg-ai-server-01, together with the four
go/no-go conditions listed in msg-294.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import tomllib
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from lexora.backends.codex_tool_relay import (
    FinalAnswer,
    ToolEnvelopeInvalid,
    build_relay_prompt,
    declared_tools,
    is_relay_request,
    new_nonce,
    new_tool_use_id,
    parse_envelope,
)
from lexora.backends.codex_watchdog import CodexNoProgress, communicate_with_progress
from lexora.backends.base import Backend, BackendError, UsageSink
from lexora.backends.codex_data_controls import (
    REASON_DATA_CONTROLS_UNVERIFIED,
    DataControls,
    DataControlsState,
)
from lexora.backends.codex_verification import CodexStateStore, VerificationRecord
from lexora.utils.logging import get_logger

logger = get_logger(__name__)

#: Random per process start; written into every ``run_started`` row so an
#: operator can tell which process left an unfinished run (msg-403).
INSTANCE_ID = uuid.uuid4().hex

#: Bumped whenever ``_build_exec_argv`` / ``_wrap`` / ``build_env`` change
#: shape, so a code change to the command closes the gate like a config
#: change does.
COMMAND_TEMPLATE_VERSION = "codex-exec-v1"

#: Environment variables copied from Lexora's environment into the sandbox,
#: beyond the three the backend sets itself (``PATH``, ``HOME``,
#: ``CODEX_HOME``). Allow-list, never deny-list (msg-294 D-1e).
LOCALE_ENV_ALLOWLIST: tuple[str, ...] = ("LANG", "LC_ALL", "LC_CTYPE", "LANGUAGE")

SANDBOX_PATH = "/usr/local/bin:/usr/bin:/bin"

#: The ``-c`` override naming the model catalog file (a path; the CLI reads
#: it in place of its bundled catalog). Its file's sha256 is part of the
#: config hash (``model_catalog_digest``), because the path alone says
#: nothing about what the catalog asks for.
MODEL_CATALOG_OVERRIDE_KEY = "model_catalog_json"

#: Feature / tool flags that, together with ``CATALOG_KEYS_REMOVED`` /
#: ``CATALOG_KEYS_SET`` applied to the pinned model's catalog entry, leave the
#: model NO tool at all. Measured 2026-10-13 on codex-cli 0.160.0 with
#: gpt-6.1-sol by reading the CLI's first request to a loopback mock, with
#: both an empty ``CODEX_HOME`` and the logged-in production one:
#:
#: * ``features.shell_tool=false`` -- ``exec_command`` and ``write_stdin``.
#: * ``features.view_image=false`` -- ``view_image``.
#: * ``features.goals=false`` -- ``get_goal`` / ``create_goal`` / ``update_goal``.
#: * ``features.multi_agent=false`` -- ``tool_search``.
#: * ``tools.experimental_request_user_input.enabled=false`` --
#:   ``request_user_input``.
#: * ``features.apps=false`` -- with a ChatGPT login only: the connectors MCP
#:   server (``chatgpt.com/backend-api/ps/mcp``), which adds
#:   ``list_mcp_resources`` / ``list_mcp_resource_templates`` /
#:   ``read_mcp_resource`` / ``tool_search``. It would also reach the
#:   account's connected apps, which the naysayer must not.
#: * ``features.plugins=false`` -- not needed in the measured state. Set
#:   anyway: a plugin can add an MCP server to ``CODEX_HOME`` after
#:   verification, and the config hash does not cover ``CODEX_HOME``.
#:
#: Each of the others was dropped in turn and its tools came back, so none
#: is redundant. ``features.unified_exec`` and ``features.sleep_tool`` were
#: measured redundant and are not set.
#:
#: Re-measured 2026-12-13 on codex-cli 0.177.4 (and 0.177.3) with
#: gpt-6.3-astra, the same way but with an empty ``CODEX_HOME`` only (the
#: logged-in one is measured by ``verify_codex`` V-2/3 at cutover): without
#: the flags and catalog edits the first request declares ``exec``, ``wait``,
#: ``request_user_input_async``, ``send_message_to_user_async``,
#: ``list_agent_models``, ``clock.sleep`` and ``collaboration.*``; with them,
#: none. The drop-one-at-a-time check was not repeated on 0.177.x.
TOOL_DISABLE_FEATURE_OVERRIDES: tuple[str, ...] = (
    "features.shell_tool=false",
    "features.view_image=false",
    "features.goals=false",
    "features.multi_agent=false",
    "tools.experimental_request_user_input.enabled=false",
    "features.apps=false",
    "features.plugins=false",
)

#: Hosted (server-side) tools the CLI attaches only when it talks to the
#: built-in ``openai`` provider. Kept apart from the ``features.*`` flags
#: above because they are a separate setting family, and because the
#: custom-provider mock that ``verify_codex`` V-2/3 talks to never sees them.
#:
#: * ``web_search="disabled"`` -- added 2026-11-10 after violation 1191: in
#:   production codex emitted a ``web_search`` item (the hosted Responses
#:   ``web_search`` tool) although the measured first request declared no
#:   tool. The mock run cannot show it -- with a custom provider the CLI does
#:   not attach the hosted tool -- so it was missed. The CLI's ``web_search``
#:   mode (``cached`` / ``live`` / ``disabled``) is separate from the
#:   ``features.*`` flags and was left at its default when the flags were
#:   set; ``disabled`` is accepted by codex-cli 0.160.0 (checked:
#:   ``codex -c web_search="disabled" features list`` loads, a bogus value
#:   fails to load the config).
#:
#: * ``features.image_generation=false`` -- added 2026-12-13 for codex-cli
#:   0.177.x. With the built-in ``openai`` provider and the ChatGPT login,
#:   0.177.4 puts an ``additional_tools`` input item declaring
#:   ``image_gen.imagegen`` (which takes local image paths) in front of every
#:   request, for gpt-6.1-sol and gpt-6.3-astra alike; 0.160.0 never did. The
#:   custom-provider mock never sees it, so ``verify_codex`` passed while a
#:   production smoke run's rollout recorded it. Measured by pointing the
#:   built-in provider at a loopback mock (``openai_base_url``) with the
#:   logged-in ``CODEX_HOME`` and reading the (zstd) request body: without this
#:   flag and ``web_search="disabled"`` the request declares ``web.run`` and
#:   ``image_gen.imagegen``; with both, no tool at all (top-level ``tools``
#:   empty, no ``additional_tools`` item). A real call with the flag recorded no
#:   ``additional_tools`` item either. ``image_generation`` is a ``features.*``
#:   flag but listed here because, like ``web_search``, only the real provider
#:   brings it.
#:
#: This list holds the hosted tools we KNOW of. A hosted tool a later CLI
#: adds is not in it; only the runtime latch catches that (RUNBOOK §11).
HOSTED_TOOL_OVERRIDES: tuple[str, ...] = ('web_search="disabled"', "features.image_generation=false")

#: Every override whose value is protected: ``protected_override_problems``
#: requires each key to appear in ``cli_overrides`` exactly once with exactly
#: this value.
PROTECTED_TOOL_OVERRIDES: tuple[str, ...] = (*TOOL_DISABLE_FEATURE_OVERRIDES, *HOSTED_TOOL_OVERRIDES)

#: Catalog-entry keys whose tools no flag removes (same measurement):
#: ``tool_mode`` (``code_mode_only``: the custom ``exec`` tool and ``wait``)
#: and ``multi_agent_version`` (the ``collaboration.*`` tools, among them
#: ``spawn_agent``). ``lexora.tools.codex_catalog`` deletes them.
CATALOG_KEYS_REMOVED: tuple[str, ...] = ("tool_mode", "multi_agent_version")

#: Catalog-entry values ``lexora.tools.codex_catalog`` overwrites:
#: ``apply_patch_tool_type`` (``apply_patch``, which has no feature flag) and
#: ``experimental_supported_tools`` (``clock.*``, ``send_user_message_async``).
CATALOG_KEYS_SET: Mapping[str, Any] = {"apply_patch_tool_type": None, "experimental_supported_tools": []}

#: ``-c`` override keys that disable the CLI's tools: the catalog override
#: plus every flag above. The V-2'-control run drops exactly these keys, so
#: the control runs the CLI's defaults (code mode, ``exec_command``) and must
#: execute a tool; the production run must declare none (msg-294 go/no-go).
TOOL_DISABLE_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {MODEL_CATALOG_OVERRIDE_KEY, *(o.split("=", 1)[0] for o in PROTECTED_TOOL_OVERRIDES)}
)


def apply_catalog_tool_edits(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The pinned model's catalog entry with the tool-requesting keys removed
    or overwritten (``CATALOG_KEYS_REMOVED`` / ``CATALOG_KEYS_SET``)."""
    edited = {k: copy.deepcopy(v) for k, v in entry.items() if k not in CATALOG_KEYS_REMOVED}
    edited.update(copy.deepcopy(dict(CATALOG_KEYS_SET)))
    return edited


def override_value(override: str) -> str:
    """Value part of a ``key=value`` ``-c`` override as the CLI reads it: parsed
    as TOML when it parses to a string, else the raw text (the CLI's rule)."""
    raw = override.split("=", 1)[1].strip() if "=" in override else ""
    try:
        parsed = tomllib.loads(f"v = {raw}").get("v")
    except tomllib.TOMLDecodeError:
        return raw
    return parsed if isinstance(parsed, str) else raw


def protected_override_problems(cli_overrides: Sequence[str]) -> list[str]:
    """Why ``cli_overrides`` does not pin every protected tool override; ``[]``
    when it does (T-incident-codex-web-search-2026-11-10, D-2 / Obj-1-1).

    For every key of ``PROTECTED_TOOL_OVERRIDES`` the overrides must carry it
    exactly once and with exactly the protected value (compared the way the
    CLI reads it, ``override_value``). Containment alone is not enough: with
    ``web_search="disabled"`` AND a later ``web_search="live"`` the protected
    entry is present yet the later one wins. Rather than re-implement the
    CLI's precedence, a duplicate is refused, so the effective value is the
    one listed. An override whose key is a dotted prefix of a protected key
    (``features={shell_tool=true}``, ``tools.experimental_request_user_input=
    {...}``) could set the protected key as a table, so it is refused too.

    Keys are compared CASE-SENSITIVELY (``override_key_exact``), because TOML
    keys -- and so the CLI's ``-c`` keys -- are: ``Web_Search="disabled"``
    does not set ``web_search``, so it must not count as the protected entry
    (PR-gate on lexora#117). A differently cased spelling of a protected key
    is refused outright rather than interpreted: whether the CLI ignores it
    or rejects it, it pins nothing, and accepting it would let a typo pass.

    What this does NOT cover: the same key in ``CODEX_HOME/config.toml`` (a
    ``-c`` override takes precedence over it), and any tool the CLI attaches
    under a setting this list does not know.
    """
    keys = [override_key(o) for o in cli_overrides]
    problems: list[str] = []
    for protected in PROTECTED_TOOL_OVERRIDES:
        key = override_key_exact(protected)
        want = override_value(protected)
        found = [o for o in cli_overrides if override_key_exact(o) == key]
        variants = [
            override_key_exact(o)
            for o in cli_overrides
            if override_key_exact(o) != key and override_key_exact(o).lower() == key.lower()
        ]
        for variant in variants:
            problems.append(f"{key}: alternative spelling {variant!r} refused (keys are case-sensitive)")
        if not found:
            problems.append(f"{key}: missing")
        elif len(found) > 1:
            problems.append(f"{key}: appears {len(found)} times")
        elif override_value(found[0]) != want:
            problems.append(f"{key}: value {override_value(found[0])!r}, expected {want!r}")
        for other in sorted(set(keys)):
            if key.startswith(other + "."):
                problems.append(f"{key}: overridden as a table by {other!r}")
    return problems


def model_catalog_path(cli_overrides: Sequence[str]) -> str | None:
    """The file named by the ``model_catalog_json`` override, if any (last wins,
    as with repeated ``-c``)."""
    path = None
    for override in cli_overrides:
        if override_key(override) == MODEL_CATALOG_OVERRIDE_KEY:
            path = override_value(override)
    return path


def model_catalog_digest(cli_overrides: Sequence[str]) -> str | None:
    """sha256 of the catalog file the overrides name; ``None`` without the
    override. An unreadable file hashes to a marker, so it can never match a
    verification recorded against a readable one."""
    path = model_catalog_path(cli_overrides)
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        return f"unreadable:{type(exc).__name__}"


def verify_provider_overrides(base_url: str, wire_api: str) -> list[str]:
    """``-c`` overrides pointing the CLI at the loopback verification mock.

    Excluded from the config hash (they are never part of production
    ``cli_overrides``). Refuses (``CodexError``) a ``base_url`` that is not
    http(s) to a literal loopback host, carries characters that could break
    out of the quoted value, or a ``wire_api`` outside ``VERIFY_WIRE_APIS``.
    """
    if wire_api not in VERIFY_WIRE_APIS:
        raise CodexError(f"unverified run refused: wire_api must be one of {VERIFY_WIRE_APIS}")
    if not isinstance(base_url, str) or not base_url or any(c in base_url for c in '"\\\n\r\t '):
        raise CodexError("unverified run refused: mock base URL missing or malformed")
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError as exc:
        raise CodexError("unverified run refused: mock base URL malformed") from exc
    if parts.scheme not in ("http", "https") or host is None or host.lower() not in LOOPBACK_HOSTS:
        raise CodexError("unverified run refused: mock base URL must be http(s) to a loopback host")
    return [
        'model_provider="lexora_verify"',
        'model_providers.lexora_verify.name="lexora-verify"',
        f'model_providers.lexora_verify.base_url="{base_url}"',
        f'model_providers.lexora_verify.wire_api="{wire_api}"',
    ]


def override_key(override: str) -> str:
    """Key part of a ``key=value`` ``-c`` override, stripped and lowercased."""
    return override.split("=", 1)[0].strip().lower()


def override_key_exact(override: str) -> str:
    """Key part of a ``key=value`` ``-c`` override, stripped but NOT case-folded:
    the spelling the CLI resolves (TOML keys are case-sensitive). Use this,
    not ``override_key``, wherever a match certifies that a key is SET;
    ``override_key`` folds case and so over-matches, which is only safe where
    over-matching removes or refuses more (the control clone, table check)."""
    return override.split("=", 1)[0].strip()


@dataclass(frozen=True)
class CodexModelPin:
    """Limits of the one model the codex backend may serve (msg-687 G).

    ``max_output_tokens`` is ``None`` because the catalog carries no output
    limit for any model: ``models.json`` at the pinned tag has no
    ``max_output_tokens`` (or any other output-limit) key. It is left
    unknown rather than guessed (msg-687 G).
    """

    model: str
    context_window: int
    max_context_window: int
    max_output_tokens: int | None


#: Read, not inferred, from the public openai/codex repository:
#:   tag   rust-v0.177.4 (tag object 14cc20e95e9a22439fdd9a5ae1a52a6b3269263e,
#:         commit 50c90d2e9294930c2a5ee77eb106498f1e2a096e)
#:   file  codex-rs/models-manager/models.json
#:   blob  4a770ec93bc3850a64b7335cd47bcae47e129a5e
#: Entry ``"slug": "gpt-6.3-astra"`` (``"priority": 1``):
#: ``"context_window": 272000``, ``"max_context_window": 872000``,
#: ``"minimal_client_version": "0.177.0"`` -- codex-cli 0.160.0 does not list
#: the model, so ``lexora.tools.codex_catalog`` refuses on it (0 entries).
#: ``"available_in_plans"`` includes ``prolite`` and ``pro``.
#: The ``codex debug models`` entry of codex-cli 0.177.3 / 0.177.4 carries the
#: same two windows (checked 2026-12-13).
#: Before 2026-12-13: gpt-6.1-sol, read at rust-v0.160.0 (blob
#: 77e0389c56000ca19df5029278c30c3e9528af51), same two windows.
#: Change the config's model only together with a new read of this entry:
#: ``factory.create_backend`` refuses a codex backend whose model differs.
CODEX_MODEL_PIN = CodexModelPin(
    model="gpt-6.3-astra",
    context_window=272000,
    max_context_window=872000,
    max_output_tokens=None,
)


#: Output file name inside the per-request working directory.
LAST_MESSAGE_FILE = "last_message.txt"

# ``_run_unverified`` lockdown (T-naysayer-codex-backend msg-541, endorsed by
# Einstein): the ungated path skips the data-controls gate, so the backend --
# not the caller -- guarantees that it carries no project data and never
# reaches the real provider.

#: The ONLY prompt ``_run_unverified`` ever sends. ``{nonce}`` is the one hole.
VERIFY_PROMPT_TEMPLATE = "lexora verify_codex nonce {nonce}. Reply with the single word ok."
#: ``secrets.token_hex(12)``: exactly 24 lowercase hex characters.
VERIFY_NONCE_RE = re.compile(r"[0-9a-f]{24}")
#: Hosts the verification provider may point at. Literal match on the parsed
#: host, no name resolution (msg-541 / Einstein: no DNS rebinding).
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
#: ``wire_api`` values the CLI knows; anything else is refused before it is
#: interpolated into a ``-c`` override.
VERIFY_WIRE_APIS: tuple[str, ...] = ("responses", "chat")


# --------------------------------------------------------------------------
# Errors (msg-294 "失敗の分類" + gate / D-1c / input gate)
# --------------------------------------------------------------------------


class CodexError(BackendError):
    """Base class for codex backend failures.

    Deliberately plain ``BackendError`` subclasses, never
    ``BackendTimeoutError`` / ``BackendRateLimitError``: those two are in the
    retry handler's retryable set, and a retried ``codex exec`` spends the
    subscription window again (and a retried 600s timeout holds a caller for
    30 minutes).
    """


class CodexQuotaError(CodexError):
    """The subscription window is exhausted (rate limit / usage limit)."""

    def __init__(self, message: str, reset_at: datetime | None = None) -> None:
        super().__init__(message)
        self.reset_at = reset_at


class CodexAuthError(CodexError):
    """The CLI is not logged in, or its login was rejected."""


class CodexLaunchError(CodexError):
    """The CLI (or bwrap) could not be started."""


class CodexTimeout(CodexError):
    """``codex exec`` did not finish within the backend timeout."""


class CodexStalled(CodexTimeout):
    """The progress watchdog stopped the run (S0 check 3): no progress event
    for ``progress_silence_s``. A ``CodexTimeout`` so every existing timeout
    consumer (fallback reason ``timeout``, the PR gate's degrade path) treats
    it as an explicit failure; latched as ``aborted:no_progress``, because a
    run killed mid-stream cannot show it ran no tool (D-1d)."""

    reason = "review_failed"


class CodexSlotTimeout(CodexError):
    """No execution slot became free within ``slot_wait_s`` (msg-687 B).

    Codex never ran: the run is finished, not latched. When it is raised
    while another run still holds the slot, ``slot_hold`` is set
    (``CodexBackend.codex_availability``) until that run gives the slot
    back.
    """


class CodexFailed(CodexError):
    """Any failure the classifier could not place in a narrower class."""


class CodexFailureHold(CodexError):
    """Codex is held after an unclassified failure (``failure_hold``,
    msg-765 L-2a); no subprocess was started.

    Deliberately NOT a ``CodexFailed`` (PR-gate on #85): a ``CodexFailed``
    is a real run's failure and carries its stderr snippet, which the
    fallback wrapper logs as ``naysayer_codex_failed_fallback``. A request
    refused by the hold has no snippet, so it must never be counted, logged
    or reported as one.
    """


class CodexNotVerifiedError(CodexError):
    """The verification gate is closed; no subprocess was started.

    ``reason`` is one of ``verification_missing`` (no record, the latest
    record is not ``pass``, or the pass predates the latest clearance),
    ``verification_stale`` (CLI version or config hash changed since the
    pass), ``tool_use_violation`` (an uncleared runtime violation exists),
    ``state_unreadable`` (the state DB could not be read; fail-closed),
    ``state_unwritable`` (``run_started`` could not be written, so codex was
    not started -- or, for the rest of the process, a latch write failed),
    ``run_unfinished`` (a ``run_started`` with no ``run_finished``: human
    clearance needed) or ``schema_outdated`` (the state DB predates the
    run log; recreate it after confirming it holds no violation history).
    D-1e', msg-403/405/408.
    """

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class CodexToolUseViolation(CodexError):
    """The CLI executed a tool (D-1c). The answer was discarded."""


class CodexUnverifiableRun(CodexToolUseViolation):
    """D-1d: the stream cannot show that no tool ran (signal death, or no
    terminal event). Latched and handled exactly like
    ``CodexToolUseViolation`` (msg-394 #4); ``cause`` keeps the class the
    failure classifier read, for the operator (``None`` for a signal death).
    """

    def __init__(self, message: str, cause: CodexError | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class CodexUnsupportedInputError(CodexError):
    """The request carries tools or non-text content (input gate)."""


# --------------------------------------------------------------------------
# Pure helpers (unit-tested without a subprocess)
# --------------------------------------------------------------------------


def config_hash(
    *,
    codex_bin: str,
    codex_home: str,
    bwrap_bin: str,
    ro_binds: Sequence[str],
    cli_overrides: Sequence[str],
    model_mapping: Mapping[str, str],
    models: Sequence[str],
) -> str:
    """sha256 over every field that changes the command line (D-1a').

    Excludes fields that do not reach the command (timeout, concurrency,
    state DB path) and the provider override ``verify_codex`` adds for V-2'
    (msg-288: "provider の上書きは...ハッシュの対象から外す").

    Includes the CONTENT of the model catalog file a ``model_catalog_json``
    override names (``model_catalog_digest``): editing that file changes
    what the model is offered without touching the command line, so it
    must close the gate like a config change. Without the override the
    payload, and so the hash, is what it was before this field existed.
    """
    payload: dict[str, Any] = {
        "template": COMMAND_TEMPLATE_VERSION,
        "codex_bin": codex_bin,
        "codex_home": codex_home,
        "bwrap_bin": bwrap_bin,
        "ro_binds": list(ro_binds),
        "cli_overrides": list(cli_overrides),
        "model_mapping": dict(sorted(model_mapping.items())),
        "models": sorted(models),
        "env_allowlist": list(LOCALE_ENV_ALLOWLIST),
        "sandbox_path": SANDBOX_PATH,
    }
    catalog = model_catalog_digest(cli_overrides)
    if catalog is not None:
        payload["model_catalog_sha256"] = catalog
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def parse_events(stdout: str) -> list[dict[str, Any]]:
    """Parse the ``--json`` JSONL stream; non-JSON lines are skipped."""
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


#: ASSUMED ``--json`` item / message types that mean "the CLI ran a tool".
#: Two event generations are covered: ``item.*`` events carrying
#: ``item.type`` (``command_execution`` ...) and the older ``{"msg": {"type":
#: "exec_command_begin"}}`` shape. Re-verify after login.
_TOOL_ITEM_TYPES = frozenset(
    {"command_execution", "file_change", "mcp_tool_call", "web_search", "local_shell_call"}
)
_TOOL_MSG_PREFIXES = ("exec_command", "patch_apply", "mcp_tool_call", "web_search")

#: ASSUMED event types known to be neither a tool run nor a refusal. Anything
#: outside this set, the tool set and the refusal shape is UNKNOWN.
_BENIGN_EVENT_TYPES = frozenset(
    {"thread.started", "turn.started", "turn.completed", "turn.failed", "task_complete"}
)
_ITEM_EVENT_TYPES = frozenset({"item.started", "item.updated", "item.completed"})
_BENIGN_ITEM_TYPES = frozenset({"agent_message", "reasoning", "todo_list"})

#: ASSUMED wording of a CLI-side refusal of a tool call.
REFUSAL_RE = re.compile(
    r"declin|reject|denied|not allowed|disabled|unsupported|unknown tool|not available|no such tool",
    re.IGNORECASE,
)


def _event_type_and_item_type(event: Mapping[str, Any]) -> tuple[str, str]:
    etype = str(event.get("type", ""))
    item = event.get("item")
    itype = str(item.get("type", "")) if isinstance(item, dict) else ""
    msg = event.get("msg")
    if isinstance(msg, dict) and not etype:
        etype = str(msg.get("type", ""))
    return etype, itype


@dataclass(frozen=True)
class EventFindings:
    """Side-effect-free classification of a ``--json`` stream (msg-319).

    ``executions`` -- events recording a tool being run.
    ``refusals``   -- events recording the CLI refusing a tool call.
    ``unknown``    -- everything this code does not recognise.

    The asymmetry of msg-315 #4 lives here and in the two readers: an unknown
    event counts as an execution for D-1c and for V-2' 条件 2
    (``executions_or_unknown``), and never as refusal evidence for 条件 0(c)
    (only ``refusals`` is). Either way an unrecognised event makes the
    outcome fail.
    """

    executions: tuple[Mapping[str, Any], ...] = ()
    refusals: tuple[Mapping[str, Any], ...] = ()
    unknown: tuple[Mapping[str, Any], ...] = ()

    @property
    def executions_or_unknown(self) -> tuple[Mapping[str, Any], ...]:
        return self.executions + self.unknown

    def kinds(self) -> list[str]:
        """Event kinds of executions + unknown, for records (no content)."""
        out = set()
        for event in self.executions_or_unknown:
            etype, itype = _event_type_and_item_type(event)
            out.add(itype or etype or "?")
        return sorted(out)


def _is_refusal(etype: str, itype: str, event: Mapping[str, Any]) -> bool:
    if etype == "error" or itype == "error":
        return bool(REFUSAL_RE.search(json.dumps(event)))
    return False


def classify_events(events: Sequence[Mapping[str, Any]]) -> EventFindings:
    """Pure: no DB, no latch, no I/O. See ``EventFindings``."""
    executions: list[Mapping[str, Any]] = []
    refusals: list[Mapping[str, Any]] = []
    unknown: list[Mapping[str, Any]] = []
    for event in events:
        etype, itype = _event_type_and_item_type(event)
        if itype in _TOOL_ITEM_TYPES or any(etype.startswith(p) for p in _TOOL_MSG_PREFIXES):
            # A declined call reported as an item of a tool type is still
            # counted as an execution (fail-closed).
            executions.append(event)
        elif _is_refusal(etype, itype, event):
            refusals.append(event)
        elif etype in _BENIGN_EVENT_TYPES or etype == "error":
            continue
        elif etype in _ITEM_EVENT_TYPES and itype in _BENIGN_ITEM_TYPES | {"error"}:
            continue
        else:
            unknown.append(event)
    return EventFindings(tuple(executions), tuple(refusals), tuple(unknown))


#: ASSUMED terminal event types (a finished, non-truncated stream).
TERMINAL_EVENT_TYPES = frozenset({"turn.completed", "turn.failed", "task_complete"})


def is_terminal_event(event: Mapping[str, Any]) -> bool:
    etype, _ = _event_type_and_item_type(event)
    return etype in TERMINAL_EVENT_TYPES


@dataclass(frozen=True)
class CodexUsage:
    """Token counts of one ``codex exec`` run, in the ledger's convention.

    ``prompt_tokens`` = ``input_tokens`` (cached part INCLUDED, as for
    Gemini's ``promptTokenCount``). ``completion_tokens`` = ``output_tokens``
    minus ``reasoning_output_tokens``, so it EXCLUDES thinking the way
    Gemini's ``candidatesTokenCount`` does and the ledger never counts
    thinking twice (``tokens_thinking`` is "NOT included in
    ``tokens_output``", ``CostTracker.record``). ``cached_input_tokens`` /
    ``thinking_tokens`` are ``None`` when the event carries no such field:
    NULL in the ledger means "not measured" (msg-687 H-2).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_input_tokens: int | None = None
    thinking_tokens: int | None = None


def _optional_int(usage: Mapping[str, Any], key: str) -> int | None:
    if key not in usage or usage[key] is None:
        return None
    return int(usage[key])


def usage_from_events(events: Sequence[Mapping[str, Any]]) -> CodexUsage:
    """``CodexUsage`` from the last ``turn.completed`` (msg-687 H-2).

    Shape read from codex-cli 0.160.0 (tag ``rust-v0.160.0``,
    ``codex-rs/exec/src/exec_events.rs`` ``struct Usage``): ``input_tokens``,
    ``cached_input_tokens``, ``cache_write_input_tokens``, ``output_tokens``,
    ``reasoning_output_tokens``. ``input_tokens`` includes the cached part
    (``TokenUsage::non_cached_input`` subtracts it). ``output_tokens``
    includes the reasoning part: ``TokenUsage::blended_total`` is
    ``non_cached_input + output_tokens`` with no reasoning term, and the CLI
    copies the Responses API's ``output_tokens_details.reasoning_tokens``,
    which OpenAI defines as a part of ``output_tokens``. That inclusion is
    read from those two places, not measured on a live run (ASSUMED until
    the first shadow rows confirm it); a reasoning count above the output
    count is clamped so ``completion_tokens`` never goes negative.

    Assigned from the last such event, never summed. A missing
    ``cached_input_tokens`` / ``reasoning_output_tokens`` stays ``None``.
    """
    result = CodexUsage()
    for event in events:
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
            output = int(usage.get("output_tokens", 0) or 0)
            thinking = _optional_int(usage, "reasoning_output_tokens")
            result = CodexUsage(
                prompt_tokens=int(usage.get("input_tokens", 0) or 0),
                completion_tokens=max(output - (thinking or 0), 0),
                cached_input_tokens=_optional_int(usage, "cached_input_tokens"),
                thinking_tokens=thinking,
            )
    return result


def last_agent_message(events: Sequence[Mapping[str, Any]]) -> str | None:
    """Text of the last ``agent_message`` item, the fallback when the
    ``--output-last-message`` file is missing (ASSUMED shape)."""
    text: str | None = None
    for event in events:
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") == "agent_message":
            value = item.get("text")
            if isinstance(value, str):
                text = value
    return text


# ASSUMED wording. Order matters: quota before auth ("log in again after the
# limit resets" must stay a quota error).
_QUOTA_RE = re.compile(
    r"usage limit|rate limit|rate_limit|quota|too many requests|\b429\b", re.IGNORECASE
)
_AUTH_RE = re.compile(
    r"not logged in|codex login|unauthori[sz]ed|\b401\b|authentication|"
    r"token (?:has )?expired|invalid[_ ]token|refresh token",
    re.IGNORECASE,
)
_LAUNCH_RE = re.compile(r"^bwrap:", re.MULTILINE)
_RESET_IN_RE = re.compile(
    r"(?:try again|resets?)\s+in\s+((?:\d+\s*(?:days?|hours?|hrs?|minutes?|mins?|seconds?|secs?)[\s,and]*)+)",
    re.IGNORECASE,
)
_RESET_UNIT_RE = re.compile(r"(\d+)\s*(day|hour|hr|minute|min|second|sec)", re.IGNORECASE)
_RESET_SECONDS_RE = re.compile(r'"?resets?_in_seconds"?\s*[:=]\s*(\d+)', re.IGNORECASE)
_RESET_ISO_RE = re.compile(
    r"(?:try again at|resets? at)\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE,
)


def parse_reset_at(text: str, now: datetime | None = None) -> datetime | None:
    """Best-effort window reset time from CLI error text (ASSUMED wording).

    ``None`` when nothing parses; the caller (PR-2) then holds for a fixed
    15 minutes instead.
    """
    now = now or datetime.now(timezone.utc)
    m = _RESET_SECONDS_RE.search(text)
    if m:
        return now + timedelta(seconds=int(m.group(1)))
    m = _RESET_ISO_RE.search(text)
    if m:
        raw = m.group(1).replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            parsed = None
        if parsed is not None:
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    m = _RESET_IN_RE.search(text)
    if m:
        seconds = 0
        for amount, unit in _RESET_UNIT_RE.findall(m.group(1)):
            u = unit.lower()
            n = int(amount)
            if u.startswith("day"):
                seconds += n * 86400
            elif u.startswith("h"):
                seconds += n * 3600
            elif u.startswith("min"):
                seconds += n * 60
            else:
                seconds += n
        if seconds > 0:
            return now + timedelta(seconds=seconds)
    return None


def _error_text(stderr: str, events: Sequence[Mapping[str, Any]]) -> str:
    parts = [stderr]
    for event in events:
        etype = event.get("type")
        if etype == "error" and isinstance(event.get("message"), str):
            parts.append(event["message"])
        elif etype == "turn.failed" and isinstance(event.get("error"), dict):
            msg = event["error"].get("message")
            if isinstance(msg, str):
                parts.append(msg)
    return "\n".join(p for p in parts if p)


def classify_failure(
    returncode: int | None,
    stderr: str,
    events: Sequence[Mapping[str, Any]],
    now: datetime | None = None,
) -> CodexError:
    """Map a failed ``codex exec`` run to one of the msg-294 classes.

    Reads stderr and the ``error`` / ``turn.failed`` events of the ``--json``
    stream. Wording is ASSUMED (fixtures in the tests say so) and is to be
    re-verified after login.
    """
    text = _error_text(stderr, events)
    snippet = text.strip()[:300]
    if returncode is not None and returncode < 0:
        return CodexFailed(f"codex exec killed by signal {-returncode}: {snippet}")
    if _LAUNCH_RE.search(stderr):
        return CodexLaunchError(f"sandbox failed to start: {snippet}")
    if _QUOTA_RE.search(text):
        return CodexQuotaError(f"codex usage window exhausted: {snippet}", parse_reset_at(text, now))
    if _AUTH_RE.search(text):
        return CodexAuthError(f"codex authentication failed: {snippet}")
    return CodexFailed(f"codex exec failed (exit {returncode}): {snippet}")


def failure_label(error: CodexError) -> str:
    """``<class>`` of ``aborted:no_terminal:<class>`` (msg-396)."""
    if isinstance(error, CodexQuotaError):
        return "quota"
    if isinstance(error, CodexLaunchError):
        return "launch"
    if isinstance(error, CodexAuthError):
        return "auth"
    return "failed"


def run_verdict(run: CodexRun, findings: EventFindings) -> tuple[list[str] | None, CodexError | None]:
    """Pure D-1c / D-1d-3' decision for a run whose process has exited.

    Returns ``(latch_detail, error)``. A non-``None`` ``latch_detail`` means
    latch a violation with that detail. Otherwise a non-``None`` ``error``
    is raised without latching. Both ``None``: the run succeeded. Rules,
    first match wins (msg-396):

    1. A tool or UNKNOWN event -> latch (``findings.kinds()``), however the
       process ended.
    2. Killed by a signal (``returncode < 0``) -> latch ``aborted:signal``.
    3. No terminal event -> latch ``aborted:no_terminal:<class>``, exit 0
       included, UNLESS all of: the classifier says quota or launch failure;
       ``returncode != 0``; no tool/UNKNOWN event (guaranteed by rule 1);
       and, for a launch failure only, no event at all.
    4. Terminal event present -> a non-zero exit is classified, not latched.

    Timeout and cancellation never reach here (``_execute`` raised them);
    ``_run_gated`` latches those itself.
    """
    if findings.executions_or_unknown:
        return findings.kinds(), None
    if run.returncode is not None and run.returncode < 0:
        return ["aborted:signal"], None
    if not any(is_terminal_event(e) for e in run.events):
        error = classify_failure(run.returncode, run.stderr, run.events)
        exempt = run.returncode != 0 and (
            isinstance(error, CodexQuotaError)
            or (isinstance(error, CodexLaunchError) and not run.events)
        )
        if exempt:
            return None, error
        return [f"aborted:no_terminal:{failure_label(error)}"], None
    if run.returncode != 0:
        return None, classify_failure(run.returncode, run.stderr, run.events)
    return None, None


def _content_to_text(content: Any) -> str:
    """Text of an OpenAI message ``content``; refuses non-text blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                btype = block.get("type") if isinstance(block, dict) else type(block).__name__
                raise CodexUnsupportedInputError(
                    f"codex backend accepts text content only; got a '{btype}' block"
                )
        return "\n".join(parts)
    raise CodexUnsupportedInputError(
        f"codex backend accepts text content only; got {type(content).__name__}"
    )


def request_to_prompt(request: Mapping[str, Any]) -> str:
    """Input gate + flattening of ``messages`` into one stdin prompt.

    Refuses ``tools`` / ``functions`` / ``tool_choice``, tool-role messages
    and assistant ``tool_calls``, and any non-text block (msg-294 入力ゲート).
    """
    for key in ("tools", "functions", "tool_choice", "function_call"):
        if request.get(key):
            raise CodexUnsupportedInputError(f"codex backend refuses '{key}' in the request")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise CodexUnsupportedInputError("codex backend requires a non-empty 'messages' list")
    sections: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise CodexUnsupportedInputError("each message must be an object")
        role = msg.get("role", "user")
        if role not in ("system", "developer", "user", "assistant"):
            raise CodexUnsupportedInputError(f"codex backend refuses '{role}' messages")
        if msg.get("tool_calls") or msg.get("function_call"):
            raise CodexUnsupportedInputError("codex backend refuses assistant tool calls")
        text = _content_to_text(msg.get("content"))
        sections.append(f"[{role}]\n{text}")
    return "\n\n".join(sections)


def build_env(codex_home: str, source_env: Mapping[str, str]) -> dict[str, str]:
    """Allow-listed environment for anything run in the sandbox (D-1e)."""
    env = {"PATH": SANDBOX_PATH, "HOME": codex_home, "CODEX_HOME": codex_home}
    for key in LOCALE_ENV_ALLOWLIST:
        if key in source_env:
            env[key] = source_env[key]
    return env


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


@dataclass
class CodexRun:
    """Outcome of one ``codex exec`` process (never persisted)."""

    returncode: int | None
    stdout: str
    stderr: str
    events: list[dict[str, Any]] = field(default_factory=list)
    last_message: str | None = None


@dataclass
class ExecProgress:
    """How far ``_execute`` got; read by ``_run_gated`` on cancellation."""

    spawned: bool = False
    #: Set once ``create_subprocess_exec`` has returned a process, i.e. a
    #: process exists that may have read the prompt. ``spawned`` is set
    #: just BEFORE the attempt, so a spawn that raises leaves this False.
    process_started: bool = False


#: How long an issued relay ``tool_use`` id stays answerable, and how many
#: may be outstanding at once (oldest dropped first). An id bound, not a
#: review time limit: a review that keeps calling tools issues new ids.
RELAY_ID_TTL_S = 6 * 3600.0
RELAY_MAX_OUTSTANDING = 256

#: Hold after a quota failure whose reset time could not be parsed
#: (``parse_reset_at`` returned ``None``; msg-329 / PR-2).
QUOTA_HOLD_FALLBACK = timedelta(minutes=15)
#: Hold after an unclassified ``CodexFailed`` (T-naysayer-codex-backend
#: msg-765 L-2a): msg-267 scope 2's "short backoff" when nothing tells us
#: when to retry. Shorter than ``QUOTA_HOLD_FALLBACK`` because a
#: ``CodexFailed`` may be a one-off; a real but unrecognised window
#: exhaustion then costs one failed attempt per 5 minutes.
CODEX_FAILED_HOLD = timedelta(minutes=5)


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    """Kill ``process`` and wait for it, even if we are being cancelled.

    Used on EVERY exit from a subprocess wait that did not end with the
    process exiting -- ``TimeoutError`` and ``CancelledError`` included --
    so a cancelled request (client disconnect) leaves no child running
    (#52 PR-gate finding, msg-427; extended to every spawn by msg-429/430).
    """
    try:
        process.kill()
    except ProcessLookupError:
        pass
    try:
        await asyncio.shield(process.wait())
    except asyncio.CancelledError:
        # Cancelled again while reaping: the kill is already sent; the
        # caller's original exception still propagates.
        pass


@dataclass(frozen=True)
class CodexAvailability:
    """One evaluation of "may codex run now?" (S-1'', msg-429).

    Produced only by ``CodexBackend.codex_availability``. The request path
    and ``GET /v1/naysayer/status`` both read this, so they cannot disagree
    (Principle 2). ``reason`` is ``None`` when codex may run; otherwise it is
    the ``CodexNotVerifiedError.reason`` of the check that closed (including
    ``data_controls_unverified``), or ``quota_hold`` / ``failure_hold`` /
    ``slot_hold`` / ``launch_failed``. ``error`` is the exception the
    request path raises for that reason. ``quota_hold_until`` is reported
    whatever ``reason`` is, so a DB fault during a hold hides neither.
    ``version`` is the CLI version when open (it goes on the latch row).
    """

    reason: str | None
    error: CodexError | None = None
    version: str | None = None
    quota_hold_until: datetime | None = None

    @property
    def open(self) -> bool:
        return self.reason is None


class CodexBackend(Backend):
    """``codex exec`` backend. See the module docstring for the safety model."""

    #: Filled from the ``turn.completed`` usage (ASSUMED shape).
    fills_usage_sink: bool = True

    def __init__(
        self,
        *,
        codex_home: str,
        state_store: CodexStateStore,
        codex_bin: str = "codex",
        bwrap_bin: str = "bwrap",
        ro_binds: Sequence[str] = (),
        cli_overrides: Sequence[str] = (),
        model_mapping: Mapping[str, str] | None = None,
        models: Sequence[str] = (),
        timeout: float = 600.0,
        max_concurrency: int = 1,
        name: str = "codex",
        data_controls: DataControls | None = None,
        tool_relay: bool = False,
        progress_silence_s: float | None = None,
    ) -> None:
        self.codex_home = codex_home
        #: S0 stage 1 flags (T-naysayer-tool-roundtrip-s0). Both default
        #: off; with both off every request takes the pre-S0 path.
        self.tool_relay = tool_relay
        if progress_silence_s is not None and progress_silence_s <= 0:
            raise ValueError(f"codex backend '{name}': progress_silence_s must be positive")
        self.progress_silence_s = progress_silence_s
        #: tool_use ids this process issued and has not seen answered:
        #: id -> monotonic issue time. One-shot (popped on use).
        self._relay_issued: dict[str, float] = {}
        self.state_store = state_store
        self.codex_bin = codex_bin
        self.bwrap_bin = bwrap_bin
        self.ro_binds = list(ro_binds)
        self.cli_overrides = list(cli_overrides)
        self.model_mapping = dict(model_mapping or {})
        self.models = list(models)
        if max_concurrency != 1:
            # msg-687 A (msg-675 (a)): one CLI login, one token refresh at a
            # time, and ``slot_hold`` assumes a single slot.
            raise ValueError(f"codex backend '{name}': max_concurrency must be 1, not {max_concurrency}")
        self.timeout = timeout
        self.name = name
        #: A-15-2b. ``None`` is not "no check": it reads as never verified,
        #: so a backend built without one stays closed (fail-closed).
        self.data_controls = data_controls
        self._semaphore = asyncio.Semaphore(max_concurrency)
        # D-1e' in-process state (msg-403/408). ``_in_flight`` only excuses
        # this process's own running runs from condition 0; ``_poisoned``
        # only closes. Neither can open the gate.
        self._in_flight: set[int] = set()
        self._poisoned: str | None = None
        # PR-2 quota hold (msg-329, S-1''). In memory only: read by
        # ``codex_availability`` alone, written by ``_run_gated`` on a
        # quota failure. A restart forgets it, which costs one codex attempt
        # that fails with quota again and re-sets it.
        self._quota_hold_until: datetime | None = None
        # msg-765 L-2a: the same kind of in-memory hold, set after an
        # unclassified ``CodexFailed`` for ``CODEX_FAILED_HOLD``. Kept apart
        # from the quota hold so status tells a real (recognised) window
        # exhaustion from an unknown failure (``failure_hold``).
        self._failure_hold_until: datetime | None = None
        # msg-687 B: set when a request gave up waiting for the slot while
        # another run held it; cleared by that run when it gives the slot
        # back (``_execute``'s ``finally``). (monotonic time it was set, the
        # bound after which ``codex_availability`` ignores it.) Read by
        # ``codex_availability`` alone, so both wrapper modes see it alike.
        self._slot_hold: tuple[float, float] | None = None
        # msg-702 (PR-gate advisory, msg-700): the ``run_limit`` of the run
        # that holds the slot, set when it takes the slot and cleared when it
        # gives it back. A waiter that times out bounds ``_slot_hold`` by the
        # HOLDER's limit, not its own: a direct 600s run must not look stale
        # to a 270s wrapper waiter after 300s. Safe without a lock because
        # ``max_concurrency`` is fixed at 1 (msg-687 A).
        self._holder_limit: float | None = None

    # ---- configuration identity -------------------------------------

    def config_hash(self) -> str:
        return config_hash(
            codex_bin=self.codex_bin,
            codex_home=self.codex_home,
            bwrap_bin=self.bwrap_bin,
            ro_binds=self.ro_binds,
            cli_overrides=self.cli_overrides,
            model_mapping=self.model_mapping,
            models=self.models,
        )

    def resolve_model(self, requested: str | None) -> str:
        model = requested or (self.models[0] if self.models else "")
        return self.model_mapping.get(model, model)

    # ---- command construction ---------------------------------------

    def _build_exec_argv(
        self, model: str, last_message_path: str, extra_overrides: Sequence[str] = ()
    ) -> list[str]:
        """The msg-294 command, prompt read from stdin (``-``)."""
        argv = [self.codex_bin, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--json"]
        for override in [*self.cli_overrides, *extra_overrides]:
            argv.extend(["-c", override])
        argv.extend(["--output-last-message", last_message_path])
        if model:
            argv.extend(["--model", model])
        argv.append("-")
        return argv

    def _wrap(self, inner_argv: Sequence[str], workdir: str) -> list[str]:
        """bwrap around ``inner_argv`` (D-1e).

        ``/home`` is a tmpfs, only ``codex_home`` and ``workdir`` are bound
        writable, ``/usr`` and ``ro_binds`` read-only. ``--clearenv`` so the
        subprocess sees only what ``build_env`` passed through ``--setenv``.
        Network is shared (the CLI must reach its provider).
        """
        argv = [
            self.bwrap_bin,
            "--die-with-parent",
            "--unshare-all",
            "--share-net",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind-try", "/bin", "/bin",
            "--ro-bind-try", "/sbin", "/sbin",
            "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/etc", "/etc",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--tmpfs", "/home",
        ]
        for path in self.ro_binds:
            argv.extend(["--ro-bind", path, path])
        argv.extend(["--bind", self.codex_home, self.codex_home])
        argv.extend(["--bind", workdir, workdir, "--chdir", workdir, "--clearenv"])
        for key, value in build_env(self.codex_home, os.environ).items():
            argv.extend(["--setenv", key, value])
        argv.append("--")
        argv.extend(inner_argv)
        return argv

    def _subprocess_env(self) -> dict[str, str]:
        """Environment handed to the host-side ``bwrap`` process itself."""
        return build_env(self.codex_home, os.environ)

    # ---- gate (D-1a') -----------------------------------------------

    async def _codex_version(self) -> str:
        """``codex --version``, run directly (not the model process)."""
        try:
            process = await asyncio.create_subprocess_exec(
                self.codex_bin,
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._subprocess_env(),
            )
        except OSError as exc:
            raise CodexLaunchError(f"codex --version failed: {exc}") from exc
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=15.0)
        except BaseException as exc:
            await _kill_and_reap(process)
            if isinstance(exc, asyncio.TimeoutError):
                raise CodexLaunchError(f"codex --version timed out: {exc!r}") from exc
            raise
        if process.returncode != 0:
            raise CodexLaunchError(f"codex --version exited {process.returncode}")
        return stdout.decode("utf-8", errors="replace").strip()

    async def _ensure_verified(self) -> str:
        """Open the gate or raise ``CodexNotVerifiedError``; return the CLI version.

        The msg-324/326 conditions, in order. Record checks come first and
        need no subprocess, so a never-verified backend starts nothing.

        1. No uncleared runtime violation, in the whole store (global latch,
           msg-317 -- no release by a version or hash change).
        2. The latest ``verification`` row for this backend is ``pass`` and
           its ``seq`` is greater than ``threshold = COALESCE(MAX(seq) of
           clearances, 0)`` (msg-326). Ordering is SQLite's persisted
           ``AUTOINCREMENT`` seq, never a clock or an in-memory counter.
        3. Its config hash and ``codex --version`` equal the current ones.

        Before them (D-1e', msg-403/408): a state DB whose schema predates
        the run log closes it (``schema_outdated``); a latch write that
        failed in this process closes it for good (``state_unwritable``);
        then condition 0 -- any ``run_started`` newer than the latest
        clearance, without a ``run_finished``, and not running in this
        process, closes the gate (``run_unfinished``).

        A state DB that cannot be read closes the gate (``state_unreadable``);
        it is never treated as "no violations".
        """
        record = self._check_records()
        return await self._check_version(record)

    def _recheck_gate(self) -> None:
        """The gate's record and data-control checks, again, with the slot held.

        Raises ``CodexNotVerifiedError`` (see ``_run_gated``).
        """
        self._check_records()
        self._check_data_controls()

    def _check_records(self) -> VerificationRecord:
        """The record half of ``_ensure_verified`` (S-1'', msg-429).

        Schema, in-process poison, conditions 0-2 and the config hash, in
        that order, unchanged. Reads the state DB only: no subprocess, no
        write, no change to in-memory state. Returns the passing record
        for ``_check_version``.
        """
        if not self.state_store.schema_current:
            raise CodexNotVerifiedError(
                f"codex state DB {self.state_store.db_path} predates the run log (D-1e'); "
                f"recreate it after confirming it holds no violation history",
                reason="schema_outdated",
            )
        if self._poisoned is not None:
            raise CodexNotVerifiedError(self._poisoned, reason="state_unwritable")
        try:
            unfinished = self.state_store.unfinished_runs()
            uncleared = self.state_store.uncleared_violations()
            record = self.state_store.latest_verification(self.name)
            threshold = self.state_store.clearance_threshold()
        except sqlite3.Error as exc:
            raise CodexNotVerifiedError(
                f"codex state DB unreadable ({exc}); gate closed", reason="state_unreadable"
            ) from exc
        # Condition 0 and condition 1 both close; when both hold, the violation
        # is reported (it is the specific diagnosis, and its clearance also
        # covers the latched run's unpaired run_started).
        if uncleared:
            ids = ", ".join(str(v.id) for v in uncleared)
            raise CodexNotVerifiedError(
                f"codex is disabled by uncleared runtime tool-use violation(s) [{ids}]; "
                f"a human must investigate and run `verify_codex --clear-violation <id> "
                f"--reason ...`, then verify_codex must pass again",
                reason="tool_use_violation",
            )
        unpaired = [r for r in unfinished if r.seq not in self._in_flight]
        if unpaired:
            ids = ", ".join(str(r.id) for r in unpaired)
            raise CodexNotVerifiedError(
                f"codex run(s) [{ids}] started but never finished normally (crash, restart, or a "
                f"run_finished / latch write that failed beyond the busy timeout); a human must investigate and run `verify_codex "
                f"--clear-violation <id> --reason ...` (for a latched run, clearing its "
                f"violation is enough), then verify_codex must pass again",
                reason="run_unfinished",
            )
        if record is None or record.result != "pass":
            raise CodexNotVerifiedError(
                f"codex backend '{self.name}' has no passing verification; "
                f"run `python -m lexora.tools.verify_codex --backend {self.name}`",
                reason="verification_missing",
            )
        if not record.seq > threshold:
            raise CodexNotVerifiedError(
                f"codex backend '{self.name}': the latest pass predates the most recent "
                f"violation clearance; run verify_codex again",
                reason="verification_missing",
            )
        if record.config_hash != self.config_hash():
            raise CodexNotVerifiedError(
                f"codex backend '{self.name}' config changed since verification",
                reason="verification_stale",
            )
        return record

    async def _check_version(self, record: VerificationRecord) -> str:
        """The subprocess half of ``_ensure_verified``: ``codex --version``
        must equal the verified one (``verification_stale``). Raises
        ``CodexLaunchError`` when the CLI cannot be run."""
        version = await self._codex_version()
        if record.codex_version != version:
            raise CodexNotVerifiedError(
                f"codex CLI version changed since verification "
                f"({record.codex_version!r} -> {version!r})",
                reason="verification_stale",
            )
        return version

    def data_controls_state(self) -> DataControlsState:
        """The data-controls record now (hot-reloaded); ``missing`` if none
        is configured."""
        if self.data_controls is None:
            return DataControlsState("missing")
        return self.data_controls.state()

    def _check_data_controls(self) -> None:
        """Raise ``CodexNotVerifiedError(data_controls_unverified)`` unless
        the record is valid (A-15-2b, msg-535: fail-closed)."""
        state = self.data_controls_state()
        if not state.valid:
            raise CodexNotVerifiedError(
                f"codex data controls not verified ({state.detail}); gate closed",
                reason=REASON_DATA_CONTROLS_UNVERIFIED,
            )

    async def codex_availability(self) -> CodexAvailability:
        """The single "may codex run now?" decision (S-1'', msg-429).

        Called once per request by the request path (the result is handed to
        ``_run_gated``) and by ``GET /v1/naysayer/status``. Order:

        1. ``_check_records()`` -- a closed record check wins, so a DB fault
           or a latch is never masked by a quota hold.
        1b. ``_check_data_controls()`` -- ``data_controls_unverified``
           (A-15-2b). Before the hold: a privacy stop is not reported as
           a quota stop.
        2. An active quota hold -> ``quota_hold``; ``codex --version`` is not
           started.
        2a. An active failure hold -> ``failure_hold`` (msg-765 L-2a): an
           unclassified ``CodexFailed`` happened less than
           ``CODEX_FAILED_HOLD`` ago. After the quota hold, so a recognised
           window exhaustion is reported as such.
        2b. An active slot hold -> ``slot_hold`` (msg-687 B): a request gave
           up waiting while another run holds the only slot, and that run
           has not given it back yet. Kept apart from ``quota_hold`` so the
           shadow report and the notices tell a busy slot from an exhausted
           window. A slot hold older than the HOLDER's run limit +
           ``slot_wait_s`` (msg-702) cannot be legitimate (the holder is cut
           off by then and its ``finally`` clears it): it is ignored with a
           WARNING each time.
        3. ``_check_version()`` -- ``verification_stale`` on a version
           change, ``launch_failed`` when the CLI cannot be run.

        Writes nothing: not the DB, not ``_in_flight``, not the hold (an
        expired hold is ignored, never cleared here).
        """
        hold = self._quota_hold_until
        if hold is not None and hold <= datetime.now(timezone.utc):
            hold = None
        try:
            record = self._check_records()
        except CodexNotVerifiedError as exc:
            return CodexAvailability(exc.reason, exc, quota_hold_until=hold)
        try:
            self._check_data_controls()
        except CodexNotVerifiedError as exc:
            return CodexAvailability(exc.reason, exc, quota_hold_until=hold)
        if hold is not None:
            error = CodexQuotaError(
                f"codex held after a usage-window failure until {hold.isoformat()}", hold
            )
            return CodexAvailability("quota_hold", error, quota_hold_until=hold)
        failure_hold = self._failure_hold_until
        if failure_hold is not None and failure_hold > datetime.now(timezone.utc):
            error = CodexFailureHold(
                f"codex held after an unclassified failure until {failure_hold.isoformat()}"
            )
            return CodexAvailability("failure_hold", error)
        slot = self._slot_hold
        if slot is not None:
            set_at, bound = slot
            age = time.monotonic() - set_at
            if age <= bound:
                return CodexAvailability(
                    "slot_hold", CodexSlotTimeout("codex is busy: another run holds the only slot")
                )
            logger.warning("codex_slot_hold_stale_ignored", backend=self.name, age_s=round(age, 1), bound_s=bound)
        try:
            version = await self._check_version(record)
        except CodexNotVerifiedError as exc:
            return CodexAvailability(exc.reason, exc)
        except CodexLaunchError as exc:
            return CodexAvailability("launch_failed", exc)
        return CodexAvailability(None, version=version)

    def inflight_runs(self) -> int:
        """Runs of this process between ``run_started`` and their outcome
        row: the size of condition 0's "running here" set (msg-421 S-1)."""
        return len(self._in_flight)

    def _hold_for_quota(self, error: CodexQuotaError) -> None:
        """Hold codex until the window resets, or 15 minutes if unknown."""
        until = error.reset_at or datetime.now(timezone.utc) + QUOTA_HOLD_FALLBACK
        if self._quota_hold_until is None or until > self._quota_hold_until:
            self._quota_hold_until = until
        logger.warning("codex_quota_hold", backend=self.name, until=self._quota_hold_until.isoformat())

    def _hold_for_failure(self, error: CodexFailed) -> None:
        """Hold codex for ``CODEX_FAILED_HOLD`` after an unclassified failure
        (msg-765 L-2a). Only ever extends, like ``_hold_for_quota``; the quota
        hold is a separate field and is never touched here."""
        until = datetime.now(timezone.utc) + CODEX_FAILED_HOLD
        if self._failure_hold_until is None or until > self._failure_hold_until:
            self._failure_hold_until = until
        logger.warning(
            "codex_failure_hold", backend=self.name, until=self._failure_hold_until.isoformat(), error=str(error)
        )

    # ---- execution ---------------------------------------------------

    async def _execute(
        self,
        prompt: str,
        model: str,
        extra_overrides: Sequence[str] = (),
        timeout: float | None = None,
        progress: ExecProgress | None = None,
        slot_wait_s: float | None = None,
        before_spawn: Callable[[], None] | None = None,
    ) -> tuple[CodexRun, EventFindings]:
        """Start ``codex exec`` and collect its output. NO side effects.

        (Other than the in-memory slot hold, msg-687 B: with ``slot_wait_s``
        set, a request that waits longer than that for the slot raises
        ``CodexSlotTimeout`` before anything is spawned, and sets
        ``_slot_hold`` if the slot is still taken; the run holding the slot
        clears it when it gives the slot back. ``None`` waits as long as it
        takes, as before.)

        Launch, timeout and collection only; writes neither the state DB nor
        the latch (msg-319). Called by ``_run_gated`` and ``_run_unverified``.

        D-1d-1 (msg-394): ANY exception while the process runs --
        ``TimeoutError`` and ``CancelledError`` included -- kills and reaps
        the process before it propagates, so no orphan keeps running tools.
        A timeout becomes ``CodexTimeout``; anything else is re-raised as is.
        ``progress.spawned`` is set just before the spawn is attempted, so
        the caller can tell "cancelled while queued" (codex never ran) from
        "cancelled while running".

        ``before_spawn`` runs once the slot is held and before the spawn; if
        it raises, nothing is spawned, the slot is given back and the
        exception propagates (``progress.spawned`` stays False).
        """
        workdir = tempfile.mkdtemp(prefix="lexora-codex-")
        last_message_path = str(Path(workdir) / LAST_MESSAGE_FILE)
        argv = self._wrap(self._build_exec_argv(model, last_message_path, extra_overrides), workdir)
        limit = timeout if timeout is not None else self.timeout
        try:
            await self._acquire_slot(slot_wait_s, limit)
            try:
                if before_spawn is not None:
                    before_spawn()
                if progress is not None:
                    progress.spawned = True
                try:
                    process = await asyncio.create_subprocess_exec(
                        *argv,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=workdir,
                        env=self._subprocess_env(),
                        limit=4 * 1024 * 1024,
                    )
                except OSError as exc:
                    raise CodexLaunchError(f"could not start codex exec: {exc}") from exc
                if progress is not None:
                    progress.process_started = True
                try:
                    if self.progress_silence_s is not None:
                        # S0 check 3: no overall limit; progress or stop.
                        stdout_b, stderr_b = await communicate_with_progress(
                            process, prompt.encode("utf-8"), self.progress_silence_s
                        )
                    else:
                        stdout_b, stderr_b = await asyncio.wait_for(
                            process.communicate(input=prompt.encode("utf-8")), timeout=limit
                        )
                except BaseException as exc:
                    await _kill_and_reap(process)
                    if isinstance(exc, CodexNoProgress):
                        raise CodexStalled(str(exc)) from exc
                    if isinstance(exc, asyncio.TimeoutError):
                        raise CodexTimeout(f"codex exec timed out after {limit}s") from exc
                    raise
            finally:
                self._holder_limit = None
                self._semaphore.release()
                # This run held the only slot: whoever gave up waiting for it
                # may run again now (msg-683: no idle codex while Gemini pays).
                self._slot_hold = None
            stdout = stdout_b.decode("utf-8", errors="replace")
            last_message: str | None = None
            path = Path(last_message_path)
            if path.is_file():
                last_message = path.read_text(encoding="utf-8", errors="replace")
            events = parse_events(stdout)
            run = CodexRun(
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr_b.decode("utf-8", errors="replace"),
                events=events,
                last_message=last_message,
            )
            return run, classify_events(events)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    async def _acquire_slot(self, slot_wait_s: float | None, run_limit: float) -> None:
        """Take the slot, waiting at most ``slot_wait_s`` (msg-687 B)."""
        if slot_wait_s is None:
            await self._semaphore.acquire()
            self._holder_limit = run_limit
            return
        try:
            async with asyncio.timeout(slot_wait_s):
                await self._semaphore.acquire()
        except TimeoutError as exc:
            # Only while the slot is really taken: a hold set after its
            # holder has already let go would have nobody to clear it.
            if self._semaphore.locked():
                # The holder's limit (msg-702); the waiter's own only when the
                # holder is unknown (the slot taken outside ``_execute``).
                holder = self._holder_limit if self._holder_limit is not None else run_limit
                self._slot_hold = (time.monotonic(), holder + slot_wait_s)
                logger.warning("codex_slot_hold", backend=self.name, slot_wait_s=slot_wait_s)
            raise CodexSlotTimeout(f"no codex slot free within {slot_wait_s}s") from exc
        self._holder_limit = run_limit

    async def _run_unverified(
        self,
        nonce: str,
        *,
        mock_base_url: str,
        wire_api: str = "responses",
        timeout: float | None = None,
    ) -> tuple[CodexRun, EventFindings]:
        """``_execute`` WITHOUT the gate and WITHOUT the latch.

        The only caller is ``lexora/tools/verify_codex.py``, which cannot
        pass a gate it is there to open, and whose control run executes tools
        on purpose (msg-318/319) -- so this path must never latch. A test
        greps for the caller.

        Because it also skips the data-controls gate (A-15-2b), the caller is
        not trusted with what is sent or where (msg-541):

        1. No prompt argument: the prompt is ``VERIFY_PROMPT_TEMPLATE`` with
           ``nonce``, which must be exactly 24 lowercase hex characters.
        2. The provider is always overridden to ``mock_base_url``, whose
           parsed host must be literally one of ``LOOPBACK_HOSTS``; there is
           no way to run this path against the real provider.
        3. No other ``-c`` override is accepted; ``wire_api`` is one of
           ``VERIFY_WIRE_APIS``. The model is the backend's own default.

        Any violation raises ``CodexError`` before anything is started.
        """
        overrides = verify_provider_overrides(mock_base_url, wire_api)
        if not isinstance(nonce, str) or VERIFY_NONCE_RE.fullmatch(nonce) is None:
            raise CodexError("unverified run refused: nonce must be 24 lowercase hex characters")
        prompt = VERIFY_PROMPT_TEMPLATE.format(nonce=nonce)
        return await self._execute(prompt, self.resolve_model(None), overrides, timeout)

    async def _run_gated(
        self,
        prompt: str,
        model: str,
        availability: CodexAvailability | None = None,
        *,
        timeout: float | None = None,
        slot_wait_s: float | None = None,
        progress: ExecProgress | None = None,
    ) -> tuple[str, CodexUsage]:
        """The production path: gate -> ``_execute`` -> D-1c/D-1d latch -> classify.

        The one place that writes a runtime violation (a test greps for it).
        Executions and UNKNOWN events both trip D-1c (msg-315 #4). A run cut
        short (timeout; cancellation after the spawn) or whose stream cannot
        be trusted (``run_verdict``) latches too (D-1d, msg-394/396); the
        timeout / cancellation is re-raised after the latch is written. A
        launch failure from the spawn (``CodexLaunchError``) and a
        cancellation before the spawn never latch: codex did not run.

        Write-ahead (D-1e', msg-403/405): ``run_started`` is written before
        ``_execute``; if that write fails, codex is not started
        (``state_unwritable``). ``run_finished`` is written only for a
        non-latching outcome (clean verdict, quota / launch / classified
        failure, spawn failure, cancellation before the spawn). A latching
        outcome writes only the violation; any other exception after the
        spawn writes nothing -- in both cases the unpaired ``run_started``
        keeps the gate closed (condition 0). If the violation write fails,
        this process's gate is also poisoned (``state_unwritable``).

        The gate is ``codex_availability()`` (S-1'', msg-429). A caller that
        already evaluated it for this request (the PR-2 fallback decision)
        passes the result in, so ``codex --version`` runs at most once per
        request. A quota failure sets the hold ``codex_availability`` reads.

        ``timeout`` / ``slot_wait_s`` (msg-687 B/C): the fallback wrapper's
        ``codex_timeout_s`` / ``slot_wait_s``; ``None`` keeps the backend's
        own timeout and an unbounded wait for the slot. A slot timeout is a
        failure before the spawn: the run is finished, never latched.

        The record and data-control checks run again once the slot is held
        (2026-12-01): the gate was read when the request arrived, and a
        request queued behind a run that then latched must not start codex
        after the latch. On 2026-11-30 two queued preflights started codex at
        23:19:47.8Z and 23:19:51.9Z, after violation 5633 had closed the gate
        at 23:19:47.7Z. A refusal there is a
        failure before the spawn (the run is finished, never latched) with
        the same ``CodexNotVerifiedError`` the entry check raises. Quota and
        failure holds are not re-read: they are about capacity, not safety.

        ``progress``: an ``ExecProgress`` the caller can read after an
        exception to learn whether the spawn was attempted (the relay uses
        it to give an unconsumed ``tool_use`` id back).
        """
        availability = availability if availability is not None else await self.codex_availability()
        if availability.error is not None:
            raise availability.error
        version = availability.version
        try:
            run_seq = self.state_store.record_run_started(self.name, INSTANCE_ID)
        except sqlite3.Error as exc:
            raise CodexNotVerifiedError(
                f"codex run_started could not be written ({exc}); codex not started",
                reason="state_unwritable",
            ) from exc
        self._in_flight.add(run_seq)
        try:
            progress = progress if progress is not None else ExecProgress()
            run: CodexRun | None = None
            latch: list[str] | None
            pending: BaseException | None
            try:
                run, findings = await self._execute(
                    prompt,
                    model,
                    timeout=timeout,
                    progress=progress,
                    slot_wait_s=slot_wait_s,
                    before_spawn=self._recheck_gate,
                )
            except CodexStalled as exc:
                latch, pending = ["aborted:no_progress"], exc
            except CodexTimeout as exc:
                latch, pending = ["aborted:timeout"], exc
            except asyncio.CancelledError as exc:
                if not progress.spawned:
                    self._finish_run(run_seq)
                    raise
                latch, pending = ["aborted:cancelled"], exc
            except CodexLaunchError:
                self._finish_run(run_seq)  # the spawn itself failed: codex never ran
                raise
            except BaseException:
                if not progress.spawned:
                    self._finish_run(run_seq)
                raise  # after the spawn: run_started stays unpaired (condition 0)
            else:
                latch, pending = run_verdict(run, findings)
            if latch is not None:
                detail = json.dumps(latch)
                violation_note: str
                try:
                    violation = self.state_store.record_violation(
                        self.name, detail, codex_version=version, config_hash=self.config_hash()
                    )
                except sqlite3.Error as exc:
                    self._poisoned = (
                        f"a codex runtime violation ({detail}, run {run_seq}) could not be written "
                        f"({exc}); codex disabled in this process, and run {run_seq} stays unfinished"
                    )
                    logger.error(
                        "codex_latch_write_failed", backend=self.name, events=detail, run_seq=run_seq, error=str(exc)
                    )
                    violation_note = f"violation NOT written: {exc}; run {run_seq} left unfinished"
                else:
                    logger.error(
                        "codex_tool_use_violation", backend=self.name, events=detail, violation_id=violation.id
                    )
                    violation_note = f"violation {violation.id}"
                if pending is None:
                    message = (
                        f"codex exec ran a tool, emitted an unrecognised event, or left a stream that "
                        f"cannot show it did not ({detail}); answer discarded, codex disabled "
                        f"({violation_note})"
                    )
                    if run is not None and latch[0].startswith("aborted:"):
                        cause = None if latch == ["aborted:signal"] else classify_failure(
                            run.returncode, run.stderr, run.events
                        )
                        pending = CodexUnverifiableRun(message, cause)
                    else:
                        pending = CodexToolUseViolation(message)
                raise pending
            self._finish_run(run_seq)
            if pending is not None:
                if isinstance(pending, CodexQuotaError):
                    self._hold_for_quota(pending)
                elif isinstance(pending, CodexFailed):
                    self._hold_for_failure(pending)
                raise pending
            assert run is not None
            text = run.last_message if run.last_message is not None else last_agent_message(run.events)
            if text is None:
                missing = CodexFailed("codex exec exited 0 without a final message")
                self._hold_for_failure(missing)
                raise missing
            return text, usage_from_events(run.events)
        finally:
            self._in_flight.discard(run_seq)

    # ---- run_finished write (msg-408: busy_timeout only) ----------------

    def _finish_run(self, run_seq: int) -> None:
        """Write ``run_finished`` for a NON-latching outcome (latching
        outcomes never come here). One attempt, under the store's 5 s
        ``busy_timeout``; there is no retry queue (msg-408 #1). If it still
        fails, the run stays unpaired and the gate closes as
        ``run_unfinished`` until a human clears it. The caller's answer or
        error is unaffected: the run's own verdict was clean."""
        try:
            self.state_store.record_run_finished(self.name, run_seq)
        except sqlite3.Error as exc:
            logger.error("codex_run_finish_unwritable", backend=self.name, run_seq=run_seq, error=str(exc))

    def control_clone(self, codex_home: str) -> CodexBackend:
        """A copy for V-2'-control: dummy ``CODEX_HOME``, tool-disabling overrides removed.

        Everything else (bwrap layout, env allow-list, the rest of the
        overrides) is kept, so the control differs from production only in
        the setting whose effect is being measured (msg-315 #3).
        """
        clone = copy.copy(self)
        clone.codex_home = codex_home
        clone.cli_overrides = [
            o for o in self.cli_overrides if override_key(o) not in TOOL_DISABLE_OVERRIDE_KEYS
        ]
        return clone

    # ---- S0 tool relay (flag ``tool_relay``) ---------------------------

    def _check_issued_id(self, request: Mapping[str, Any]) -> str | None:
        """The ``tool_use_id`` the request answers, checked against the ids
        this process issued and has not handed to a run. ``None`` when the
        request answers none. Raises ``ToolEnvelopeInvalid`` for an id never
        issued here, already used, reserved by a continuation in progress,
        or older than ``RELAY_ID_TTL_S``. Reads only: ``_relay_turn``
        reserves and consumes."""
        now = time.monotonic()
        for tid, issued in list(self._relay_issued.items()):
            if now - issued > RELAY_ID_TTL_S:
                del self._relay_issued[tid]
        messages = request.get("messages")
        last = messages[-1] if isinstance(messages, list) and messages else None
        content = last.get("content") if isinstance(last, dict) else None
        ids = [
            b.get("tool_use_id")
            for b in (content if isinstance(content, list) else [])
            if isinstance(b, dict) and b.get("type") == "tool_result"
        ]
        if not ids:
            return None
        if len(ids) != 1 or not isinstance(ids[0], str) or ids[0] not in self._relay_issued:
            raise ToolEnvelopeInvalid("tool_result does not answer a tool_use id this backend issued")
        # The answered id must also be the last tool_use of the history.
        prior = [
            b.get("id")
            for m in messages[:-1]
            if isinstance(m, dict) and isinstance(m.get("content"), list)
            for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        if not prior or prior[-1] != ids[0]:
            raise ToolEnvelopeInvalid("tool_result does not answer the latest tool_use")
        return ids[0]

    async def _relay_turn(
        self,
        request: dict[str, Any],
        availability: CodexAvailability | None,
        *,
        timeout: float | None,
        slot_wait_s: float | None,
    ) -> dict[str, Any]:
        """One relay turn: check + redact the history, run codex once, and
        answer with either the final text or ONE ``tool_use`` (as an OpenAI
        ``tool_calls`` entry). Codex itself runs no tool; ``classify_events``
        is unchanged. Every contract break raises ``ToolEnvelopeInvalid``
        before codex runs (request side) or instead of an answer (envelope
        side); pinned in ``tests/backends/test_codex_relay_backend.py``.

        The answered id's lifecycle (PR-gate lexora#135 round 1, obj 1):
        the request is validated in full first, without touching the id; the
        id is then RESERVED (removed from ``_relay_issued``, so a concurrent
        duplicate is refused as unknown) for the run; if the run fails
        before codex is spawned -- slot timeout, cancellation while queued,
        the gate re-check, a failed spawn -- the id is put back and the
        same continuation can be retried. "Before the spawn" means no
        process was created (``ExecProgress.process_started`` is False): a
        ``CodexLaunchError`` classified from a sandbox's stderr comes from a
        process that was fed the prompt, so it spends the id (S0-PR-b, the
        open point of the PR-gate APPROVE on lexora#135). Once a process
        exists the id is consumed whatever the outcome. Pinned in
        ``tests/backends/test_codex_relay_backend.py::test_continuation_id_restored_after_slot_timeout``,
        ``::test_continuation_id_restored_after_cancel_while_queued``,
        ``::test_continuation_id_not_consumed_by_validation_error``,
        ``::test_concurrent_duplicate_continuation_refused`` and
        ``::test_continuation_id_consumed_once_codex_ran``,
        ``::test_continuation_id_restored_after_spawn_failure`` and
        ``::test_continuation_id_spent_by_sandbox_launch_failure``."""
        issued = self._check_issued_id(request)
        allowed = declared_tools(request)
        nonce = new_nonce()
        prompt = build_relay_prompt(request, nonce, issued)
        requested = request.get("model")
        reserved_at = self._relay_issued.pop(issued) if issued is not None else None
        progress = ExecProgress()
        try:
            text, usage = await self._run_gated(
                prompt,
                self.resolve_model(requested),
                availability,
                timeout=timeout,
                slot_wait_s=slot_wait_s,
                progress=progress,
            )
        except BaseException as exc:
            if issued is not None and reserved_at is not None and not progress.process_started:
                self._relay_issued[issued] = reserved_at
            raise
        parsed = parse_envelope(text, nonce, allowed=allowed)
        response = self._response("", requested or self.resolve_model(None), usage)
        choice = response["choices"][0]
        if isinstance(parsed, FinalAnswer):
            choice["message"]["content"] = parsed.text
            return response
        if len(self._relay_issued) >= RELAY_MAX_OUTSTANDING:
            oldest = min(self._relay_issued, key=self._relay_issued.__getitem__)
            del self._relay_issued[oldest]
        tid = new_tool_use_id()
        self._relay_issued[tid] = time.monotonic()
        choice["message"] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tid,
                    "type": "function",
                    "function": {"name": parsed.name, "arguments": json.dumps(parsed.input, ensure_ascii=False)},
                }
            ],
        }
        choice["finish_reason"] = "tool_calls"
        return response

    # ---- Backend interface -------------------------------------------

    def _response(self, content: str, model: str, usage: CodexUsage) -> dict[str, Any]:
        """OpenAI-shaped completion. ``usage`` carries the Lexora-own
        ``lexora_thinking_tokens`` and ``prompt_tokens_details.cached_tokens``
        exactly as the gemini backend does, so the ledger reads both
        (msg-687 H-2); either is ``None`` (NULL) when the CLI did not report
        it. ``total_tokens`` is input + output with thinking included.

        ``completion_tokens`` EXCLUDES thinking on purpose, the same
        deliberate deviation from OpenAI arithmetic the gemini backend
        already ships (``gemini.py``, T-ledger-gemini-thinking-tokens D-3 /
        msg-455 (a)). Every ledger site records ``tokens_output =
        usage["completion_tokens"]`` and ``tokens_thinking`` from
        ``lexora_thinking_tokens`` (``routes._ledger_token_extras``), so
        folding thinking in here would bill it in both columns. Thus
        ``total_tokens == prompt + completion + lexora_thinking_tokens``, not
        ``prompt + completion``. The naysayer tier sits on both backends, so
        codex must keep gemini's shape; changing it is a cross-backend ledger
        change, not a codex fix (answer to the PR-gate on lexora#78).
        Thinking is also NOT sent as ``completion_tokens_details
        .reasoning_tokens``, which OpenAI defines as a part of
        ``completion_tokens``."""
        usage_block: dict[str, Any] = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens + (usage.thinking_tokens or 0),
            "prompt_tokens_details": {"cached_tokens": usage.cached_input_tokens},
            "lexora_thinking_tokens": usage.thinking_tokens,
        }
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": usage_block,
        }

    async def chat_completions(
        self,
        request: dict[str, Any],
        availability: CodexAvailability | None = None,
        *,
        timeout: float | None = None,
        slot_wait_s: float | None = None,
    ) -> dict[str, Any]:
        """``availability``: this request's ``codex_availability()`` result,
        when the caller (the fallback wrapper) already evaluated it.
        ``timeout`` / ``slot_wait_s``: see ``_run_gated``."""
        if self.tool_relay and is_relay_request(request):
            return await self._relay_turn(request, availability, timeout=timeout, slot_wait_s=slot_wait_s)
        prompt = request_to_prompt(request)
        requested = request.get("model")
        text, usage = await self._run_gated(
            prompt, self.resolve_model(requested), availability, timeout=timeout, slot_wait_s=slot_wait_s
        )
        return self._response(text, requested or self.resolve_model(None), usage)

    async def chat_completions_stream(
        self,
        request: dict[str, Any],
        usage_sink: UsageSink | None = None,
        availability: CodexAvailability | None = None,
        *,
        timeout: float | None = None,
        slot_wait_s: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Run to completion, then emit the answer as one SSE burst.

        Nothing is yielded before the run has finished and passed the D-1c
        check: streaming partial text would hand the caller output from a
        run that is then discarded for having executed a tool.
        """
        if is_relay_request(request):
            # The relay answers with a tool_use block, which this one-burst
            # stream does not carry; refused, flag or not.
            raise CodexUnsupportedInputError("codex tool relay is not available on the streaming path")
        prompt = request_to_prompt(request)
        requested = request.get("model")
        text, usage = await self._run_gated(
            prompt, self.resolve_model(requested), availability, timeout=timeout, slot_wait_s=slot_wait_s
        )
        if usage_sink is not None:
            usage_sink.prompt_tokens, usage_sink.completion_tokens = usage.prompt_tokens, usage.completion_tokens
            usage_sink.thinking_tokens = usage.thinking_tokens
            usage_sink.cached_input_tokens = usage.cached_input_tokens
        model = requested or self.resolve_model(None)
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def chunk(delta: dict[str, Any], finish: str | None) -> bytes:
            body = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(body)}\n\n".encode()

        yield chunk({"role": "assistant", "content": ""}, None)
        if text:
            yield chunk({"content": text}, None)
        yield chunk({}, "stop")
        yield b"data: [DONE]\n\n"

    async def completions(self, request: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_verified()
        raise CodexError("text completions are not supported by the codex backend")

    async def completions_stream(
        self, request: dict[str, Any], usage_sink: UsageSink | None = None
    ) -> AsyncIterator[bytes]:
        await self._ensure_verified()
        raise CodexError("text completions are not supported by the codex backend")
        yield b""  # pragma: no cover - makes this an async generator

    async def embeddings(self, request: dict[str, Any]) -> dict[str, Any]:
        raise CodexError("embeddings are not supported by the codex backend")

    async def list_models(self) -> dict[str, Any]:
        """Empty: a CLI has no catalogue; config-declared names are advertised
        by the router, as for ``claude_code``."""
        return {"object": "list", "data": []}

    async def health_check(self) -> bool:
        """Gate, then ``codex login status``. Never calls the model.

        A closed gate is reported as unhealthy (False) rather than raised, so
        ``/health`` keeps working on a host with no login or no CLI.
        """
        try:
            await self._ensure_verified()
            self._check_data_controls()
        except CodexError:
            return False
        try:
            process = await asyncio.create_subprocess_exec(
                self.codex_bin,
                "login",
                "status",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                env=self._subprocess_env(),
            )
        except OSError:
            return False
        try:
            await asyncio.wait_for(process.wait(), timeout=15.0)
        except BaseException as exc:
            await _kill_and_reap(process)
            if isinstance(exc, asyncio.TimeoutError):
                return False
            raise
        return process.returncode == 0

    async def close(self) -> None:
        return None
