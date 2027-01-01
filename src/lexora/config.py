"""Configuration management for Lexora using Pydantic Settings."""

import os
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lexora.decide.config import DecisionSettings
from lexora.utils.logging import get_logger

_logger = get_logger(__name__)


class DuplicateYamlKeyError(ValueError):
    """Raised when a YAML mapping declares the same key twice.

    Purpose (T-silent-routing R-5): PyYAML's SafeLoader silently keeps the
    last value when a mapping has duplicate keys, so a config that reads
    ``naysayer: {backend: gemini} / naysayer: {backend: heavy}`` at the
    ``routing.backends`` level parses to a dict Python then sees as
    single-keyed and correct. The disagreement between what the file says
    and what the application sees is exactly the failure this branch is
    against: a config that lies is worse than a config that will not load.

    The message names the key and every line it appears on so an operator
    diffing the file can find the collision without re-parsing.

    The boundary is "written twice in one mapping in the file". A key that
    a merge key (``<<``) brings in and the mapping then states explicitly
    is *not* this error: YAML defines which of the two wins, so the file
    and the loaded config agree and there is nothing for the operator to
    fix. See ``_construct_strict_mapping``.
    """


class _StrictSafeLoader(yaml.SafeLoader):
    """SafeLoader that raises when a mapping in the file writes a key twice.

    Applied to *every* mapping in the file, not just ones the schema knows
    about. R-5 is intentionally wider than R-1a / R-1b: this loader also
    catches ``routing.tiers.frontier`` declared twice, ``models:`` entries
    with duplicated fields, and any future config key. Fixing the class
    of bug at the parser is smaller than adding a validator per field.
    """


#: ``<<``, the YAML 1.1 merge key. It is an instruction to the loader, not
#: an entry of the mapping: it contributes the anchor's pairs and then
#: disappears, it may legally appear more than once in one mapping, and
#: ``SafeLoader`` registers no constructor for it, so ``construct_object``
#: cannot build it. The duplicate check steps over it.
_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"

#: ``=``, the YAML 1.1 value key. Unlike ``<<`` this one *is* an entry:
#: ``flatten_mapping`` retags it to a plain string on its way past, so the
#: built mapping carries the key ``"="`` and two of them would be a
#: last-writer-wins exactly like any other repeated key. The check retags
#: it the same way rather than stepping over it (``flatten_mapping`` then
#: takes the already-str branch, so the outcome is unchanged).
_YAML_VALUE_TAG = "tag:yaml.org,2002:value"


def _construct_strict_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    """Build a mapping, but raise when the file writes the same key twice.

    The check reads ``node.value`` *as parsed*, before any merge key is
    resolved. That ordering is the predicate, not an implementation
    detail. PyYAML's ``SafeConstructor.flatten_mapping`` resolves
    ``<<: *anchor`` by prepending the inherited pairs into ``node.value``
    beside the explicit ones (6.0.3, verbatim: ``node.value = merge +
    node.value``). So a mapping that inherits a block and then states one
    field explicitly — the ordinary way to override an anchored default —
    carries that field twice once flattened. Checking after the flatten
    would reject it, and would do so naming two lines that belong to two
    different mappings; with ``<<: [*a, *b]`` it would name the "repeated"
    line *above* the "first seen" one, because the merged pairs are
    prepended rather than appended. Neither of those files has anything
    wrong with it, and the message tells the operator to fix it.

    Merge resolution itself is not skipped, only postponed:
    ``construct_mapping`` below calls ``flatten_mapping`` on its way to
    building the dict, so ``<<`` resolves exactly as the stock
    ``SafeLoader`` resolves it.
    """
    seen: dict[Any, tuple[int, int]] = {}
    for key_node, _ in node.value:
        if key_node.tag == _YAML_MERGE_TAG:
            continue
        if key_node.tag == _YAML_VALUE_TAG:
            key_node.tag = "tag:yaml.org,2002:str"
        # ``construct_object`` is what SafeLoader would call for each key,
        # so scalar keys become the same Python objects the default loader
        # would produce (``"heavy"`` stays ``"heavy"``, not a ScalarNode).
        key = loader.construct_object(key_node, deep=True)
        try:
            hash(key)
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found unhashable key ({exc})",
                key_node.start_mark,
            ) from exc
        if key in seen:
            first_line, first_col = seen[key]
            raise DuplicateYamlKeyError(
                f"duplicate key {key!r} in YAML mapping: first seen at "
                f"line {first_line}, column {first_col}; repeated at "
                f"line {key_node.start_mark.line + 1}, column "
                f"{key_node.start_mark.column + 1}. A YAML mapping with "
                f"duplicate keys parses to whatever the last one says, so "
                f"the file and the loaded config disagree. Fix the source "
                f"file — do not rely on the loader picking a winner."
            )
        seen[key] = (key_node.start_mark.line + 1, key_node.start_mark.column + 1)
    # Delegate the actual mapping construction to the base implementation so
    # the value nodes are converted through the normal path.
    return loader.construct_mapping(node, deep=deep)  # type: ignore[no-any-return]


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_strict_mapping,
)


#: Backend types whose implementation actually honours ``error_passthrough``.
#: This is a wiring fact, not a policy: ``backends/factory.py`` passes the
#: flag to ``AnthropicBackend`` only, and only the anthropic backend raises
#: ``BackendUpstreamError`` (gemini / vllm / openai_compatible raise plain
#: ``BackendError``, which the routes flatten to 502 by design). Extending
#: passthrough to a second backend means implementing it there and adding
#: the type here — in that order.
ERROR_PASSTHROUGH_TYPES: frozenset[str] = frozenset({"anthropic"})


# YAML section models (T-config-unprefixed-env). Every class below that
# ``create_settings`` builds from a YAML section is a ``BaseModel``, not a
# ``BaseSettings``: a ``BaseSettings`` without ``env_prefix`` fills every
# field the YAML omits from an *unprefixed* env var of the same name
# (``API_KEY`` onto every backend, ``PORT`` onto the server, ``ENABLED``
# onto rate limiting ...). ``extra="forbid"`` is written out on each one
# because ``BaseModel`` defaults to ``"ignore"`` and YAML typos must keep
# failing. Only the root ``Settings`` is a ``BaseSettings`` (``LEXORA_``
# prefix); env reads go through explicitly named variables
# (``LEXORA_FRONTIER_MODEL``, ``BackendSettings.api_key_env``).
# ``tests/test_config_unprefixed_env.py`` guards this structurally.


class ModelInfo(BaseModel):
    """Individual model information with capabilities."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Model name/identifier")
    capabilities: list[str] = Field(
        default_factory=lambda: ["general"],
        description="List of capability tags for this model",
    )
    description: str | None = Field(
        default=None, description="Human-readable description of the model"
    )


def _normalize_model_entry(v: Any) -> ModelInfo:
    """Normalize model entry to ModelInfo - accepts str or dict."""
    if isinstance(v, str):
        return ModelInfo(name=v)
    if isinstance(v, dict):
        return ModelInfo(**v)
    if isinstance(v, ModelInfo):
        return v
    raise ValueError(f"Invalid model entry: {v}")


def _normalize_models_list(v: Any) -> list[ModelInfo]:
    """Normalize models list - accepts list of str or ModelInfo dicts."""
    if v is None:
        return []
    if not isinstance(v, list):
        raise ValueError("models must be a list")
    return [_normalize_model_entry(item) for item in v]


# Type alias for models field with backward compatibility
ModelsList = Annotated[list[ModelInfo], BeforeValidator(_normalize_models_list)]


#: Timeout applied to a ``codex`` backend whose YAML does not set ``timeout``
#: (T-naysayer-codex-backend msg-294 PR-1: "timeout は 600s"). The generic
#: ``BackendSettings.timeout`` default (120s) is sized for HTTP backends and
#: would cut a naysayer review off mid-generation.
CODEX_DEFAULT_TIMEOUT_S: float = 600.0


#: ``cli_overrides`` keys refused at load time (msg-315 #2). ``model_provider``
#: / ``model_providers.*`` would make production talk to a different endpoint
#: than the one V-2' checked (V-2' adds its own provider override);
#: ``sandbox*`` / ``approval*`` / ``shell_environment_policy*`` would loosen
#: the containment the gate vouches for. ``profile`` / ``profiles.*`` are
#: refused too because selecting a profile can set any of the above
#: indirectly (added by the implementer, not in msg-315 -- see PR #46).
CODEX_FORBIDDEN_OVERRIDE_PREFIXES: tuple[str, ...] = (
    "model_provider",
    "sandbox",
    "approval",
    "shell_environment_policy",
    "profile",
)

#: Lexora's own source tree; ``ro_binds`` may not reach it.
_LEXORA_REPO_ROOT = Path(__file__).resolve().parents[2]


def _posix(path: str | Path) -> PurePosixPath:
    return PurePosixPath(Path(path).as_posix() if isinstance(path, Path) else path)


def _is_normalised(raw: str) -> bool:
    """No ``.`` / ``..`` / empty component (``//``), either separator.

    ``PurePosixPath`` computes parents syntactically, so a path carrying any
    of these has a "parent" that is not the directory bwrap will actually
    resolve (#53 PR-gate, msg-433). A trailing separator is tolerated.
    """
    parts = raw.replace("\\", "/").rstrip("/").split("/")
    # parts[0] is "" for "/srv/..." (the root) or a drive such as "C:".
    return all(part not in ("", ".", "..") for part in parts[1:])


def _overlaps(a: PurePosixPath, b: PurePosixPath) -> bool:
    """True when ``a`` equals ``b``, lies under it, or contains it."""
    return a == b or b in a.parents or a in b.parents


class CodexSettings(BaseModel):
    """Settings for a ``codex`` backend (``codex exec`` under bwrap).

    T-naysayer-codex-backend msg-294 PR-1. A plain ``BaseModel`` rather than
    ``BaseSettings`` on purpose: ``BaseSettings`` would also read these
    fields from same-named environment variables (``CODEX_HOME`` is one the
    CLI itself uses), so the process environment could silently rewrite the
    sandbox layout. Only the YAML can set them, with one named exception:
    ``LEXORA_CODEX_RO_BINDS`` appends host-specific ``ro_binds`` (see
    ``_apply_codex_host_ro_binds``), validated and hashed like YAML entries.

    ``extra="forbid"``, and **no field here or on ``BackendSettings`` can
    turn the verification gate off**. The gate (``CodexBackend._ensure_verified``)
    has no configuration surface at all; ``tests/backends/test_codex.py``
    pins both facts. Every field below that changes the command line is part
    of the config hash the gate compares, so editing one closes the gate
    until ``python -m lexora.tools.verify_codex`` passes again.
    """

    model_config = ConfigDict(extra="forbid")

    codex_home: str = Field(
        description=(
            "Dedicated CODEX_HOME holding the CLI's login. The only host "
            "directory bind-mounted into the sandbox besides /usr (read-only) "
            "and the per-request working directory. Keep it outside /home "
            "where possible: an ancestor of a bind target is visible inside "
            "the sandbox as an otherwise empty directory."
        ),
    )
    codex_bin: str = Field(default="codex", description="codex CLI executable.")
    bwrap_bin: str = Field(default="bwrap", description="bubblewrap executable.")
    ro_binds: list[str] = Field(
        default_factory=list,
        description=(
            "Extra host paths bound read-only into the sandbox (e.g. the "
            "CLI's install directory when it lives outside /usr). Hashed."
        ),
    )
    cli_overrides: list[str] = Field(
        default_factory=list,
        description=(
            "``key=value`` pairs passed to ``codex exec`` as ``-c`` overrides "
            "(e.g. the tool-disabling setting once measured). Hashed."
        ),
    )
    max_concurrency: int = Field(
        default=1,
        ge=1,
        le=1,
        description=(
            "Concurrent ``codex exec`` processes. Fixed at 1 (T-naysayer-codex-"
            "backend msg-687 A): one CLI login must not be refreshed by two "
            "runs at once, and ``slot_hold`` assumes a single slot."
        ),
    )
    tool_relay: bool = Field(
        default=False,
        description=(
            "S0 stage 1 (T-naysayer-tool-roundtrip-s0): relay the read-only "
            "tools read_file / grep / list through a text envelope. Off by "
            "default; no shipped config sets it. Turning it on for a "
            "production tier is the stage-2 human (security) decision."
        ),
    )
    progress_silence_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "S0 stage 1 check 3: when set, codex exec is read line by line "
            "with no overall time limit and is stopped after this many "
            "seconds without a progress event. Unset keeps the fixed timeout."
        ),
    )

    @model_validator(mode="after")
    def _restrict_sandbox_widening(self) -> "CodexSettings":
        """Refuse settings that would widen the sandbox (msg-315 #2).

        ``ro_binds``: absolute, normalised paths only, and none may overlap
        ``/home``, ``/root``, the parent of ``codex_home`` or Lexora's source
        tree (working directory and package root). "Overlap" includes being
        an ancestor: binding ``/`` or ``/srv`` would expose what lies under
        it, so refusing only paths *under* the sensitive roots is not enough
        (the ancestor half is the implementer's reading, see PR #46).

        ``codex_home``: absolute and normalised (#53 PR-gate, msg-433).
        Its parent is one of the sensitive roots, and that parent is taken
        syntactically; a relative ``codex_home`` made it a relative root the
        overlap check skipped, and ``/a/b/../c`` made it ``/a/b/..`` instead
        of ``/a``. Both are refused rather than normalised, so the path the
        operator wrote is the path bwrap binds and the hash covers.
        Symlinks are not resolved (the directory need not exist at load
        time); the same holds for ``ro_binds``.

        ``cli_overrides``: ``key=value`` only; keys starting with any
        ``CODEX_FORBIDDEN_OVERRIDE_PREFIXES`` entry are refused.
        """
        if not os.path.isabs(self.codex_home) or not _is_normalised(self.codex_home):
            raise ValueError(
                f"codex.codex_home {self.codex_home!r} must be an absolute, normalised path "
                f"(no '.', '..' or empty components)"
            )
        sensitive = [
            PurePosixPath("/home"),
            PurePosixPath("/root"),
            _posix(Path(self.codex_home)).parent,
            _posix(_LEXORA_REPO_ROOT),
            _posix(Path.cwd()),
        ]
        for raw in self.ro_binds:
            path = PurePosixPath(raw)
            if not raw.startswith("/") or ".." in path.parts or str(path) != raw.rstrip("/"):
                raise ValueError(f"codex.ro_binds entry {raw!r} must be an absolute, normalised path")
            for root in sensitive:
                if root.is_absolute() and _overlaps(path, root):
                    raise ValueError(
                        f"codex.ro_binds entry {raw!r} overlaps {str(root)!r}; binding it "
                        f"would widen the sandbox"
                    )
        for override in self.cli_overrides:
            key, sep, _ = override.partition("=")
            key = key.strip().lower()
            if not sep or not key:
                raise ValueError(f"codex.cli_overrides entry {override!r} must be key=value")
            if key.startswith(CODEX_FORBIDDEN_OVERRIDE_PREFIXES):
                raise ValueError(
                    f"codex.cli_overrides key {key!r} is refused: it would change the "
                    f"provider, sandbox or approval policy the verification vouches for"
                )
        return self
    state_db_path: str = Field(
        default="data/codex.db",
        description=(
            "SQLite file holding the ``codex_verification`` table and the "
            "runtime tool-use violation latch."
        ),
    )
    data_controls_file: str = Field(
        default="data/codex_data_controls.yaml",
        description=(
            "YAML file holding ``data_controls_verified_at``: when a human last "
            "confirmed the ChatGPT account does not train on our prompts "
            "(A-15-2b, deploy/RUNBOOK.md section 8). Re-read whenever it "
            "changes (no restart). Missing, unreadable or older than 365 days: "
            "codex is closed with ``data_controls_unverified``. Not part of the "
            "config hash: it changes no command line."
        ),
    )


# The backend's time limit mindwire assumes (ADR-14, under "同時実行は 1 つまでです"):
# a copy of mindwire's ``lexora/client.py`` ``LEXORA_BACKEND_TIMEOUT_SECONDS``
# (900.0 on mindwire main). mindwire cannot be imported here, so the value is
# duplicated and pinned by a test. Not 930: that is 900 + the client-side
# margin (``_CLIENT_DEFAULT_MARGIN_SECONDS``, 30), which belongs to the client
# and must not be spent inside the backend. Source: spirrow-mindwire
# T-D8-codex-backend-adr14-15-amendment msg-6612 section 2; adopted in
# T-naysayer-codex-backend msg-702.
LEXORA_BACKEND_TIMEOUT_S = 900.0


class FallbackSettings(BaseModel):
    """Settings for a ``fallback`` backend (T-naysayer-codex-backend msg-448 B-1).

    Names other backends of this config: ``primary`` must be a ``codex``
    backend and ``fallback`` a ``gemini`` backend (``RoutingSettings``
    checks both). ``mode``: ``fallback`` answers with codex and falls back
    to Gemini; ``shadow`` answers with Gemini and runs codex alongside for
    comparison (B-5); ``codex_only`` answers with codex and, when codex
    cannot answer, refuses the request instead of calling anything else
    (2026-11-10, Takahito: no Gemini on the naysayer path). ``codex_only``
    takes no ``fallback`` and no ``fallback_floor_s``; the other two modes
    require ``fallback``. Behaviour: ``lexora/backends/fallback.py``.
    """

    model_config = ConfigDict(extra="forbid")

    primary: str = Field(description="Name of the codex backend tried first.")
    fallback: str | None = Field(
        default=None,
        description=(
            "Name of the gemini backend used when codex cannot answer. Required in "
            "modes 'fallback' and 'shadow'; refused in 'codex_only'."
        ),
    )
    mode: Literal["fallback", "shadow", "codex_only"] = Field(default="fallback")
    # Time budget of one request (msg-687 C, from msg-677 objection 2).
    caller_budget_s: float = Field(
        default=LEXORA_BACKEND_TIMEOUT_S,
        gt=0,
        le=LEXORA_BACKEND_TIMEOUT_S,
        description=(
            "The backend's time limit for one answer (ADR-14: mindwire's "
            "LEXORA_BACKEND_TIMEOUT_SECONDS, 900s; never more). Each request's "
            "deadline is its arrival at the wrapper plus this."
        ),
    )
    slot_wait_s: float = Field(
        default=30.0,
        gt=0,
        description="Longest wait for the codex slot before falling back (or, in codex_only, refusing).",
    )
    codex_timeout_s: float = Field(
        default=270.0,
        gt=0,
        description=(
            "Longest a codex run may take when called through this wrapper "
            "(270 = 900 - 30 - 600: the share the budget cuts, msg-702)."
        ),
    )
    fallback_floor_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Time Gemini is guaranteed to get after codex has used its whole share. "
            "Defaults to 600 in modes 'fallback' and 'shadow'; refused in 'codex_only', "
            "where nothing runs after codex."
        ),
    )

    @model_validator(mode="after")
    def _fallback_matches_mode(self) -> "FallbackSettings":
        """``codex_only`` names no Gemini backend and no Gemini floor, so a
        config cannot look as if Gemini were still wired behind codex; the
        other two modes need both (the floor defaults to 600)."""
        if self.mode == "codex_only":
            if self.fallback is not None:
                raise ValueError(
                    f"mode 'codex_only' calls no other backend, so 'fallback' must not be set "
                    f"(got {self.fallback!r})"
                )
            if self.fallback_floor_s is not None:
                raise ValueError("mode 'codex_only' runs nothing after codex, so 'fallback_floor_s' must not be set")
            return self
        if self.fallback is None:
            raise ValueError(f"mode '{self.mode}' requires 'fallback' (the gemini backend)")
        if self.fallback_floor_s is None:
            self.fallback_floor_s = 600.0
        return self

    @property
    def floor_s(self) -> float:
        """The floor the budget reserves: 0 in ``codex_only``."""
        return self.fallback_floor_s if self.fallback_floor_s is not None else 0.0

    @model_validator(mode="after")
    def _budget_holds(self) -> "FallbackSettings":
        """``slot_wait_s + codex_timeout_s + fallback_floor_s <= caller_budget_s``
        (msg-687 C): otherwise a request that waits for the slot and then
        times out in codex leaves Gemini less than its floor. In
        ``codex_only`` the floor is 0: codex alone must fit the budget.
        Refused at load time, so Lexora does not start with such a budget."""
        check_fallback_budget(self.caller_budget_s, self.slot_wait_s, self.codex_timeout_s, self.floor_s)
        return self


def check_fallback_budget(
    caller_budget_s: float, slot_wait_s: float, codex_timeout_s: float, fallback_floor_s: float
) -> None:
    """Raise ``ValueError`` unless the msg-687 C inequality holds."""
    used = slot_wait_s + codex_timeout_s + fallback_floor_s
    if used > caller_budget_s:
        raise ValueError(
            f"fallback budget does not hold: slot_wait_s ({slot_wait_s}) + codex_timeout_s "
            f"({codex_timeout_s}) + fallback_floor_s ({fallback_floor_s}) = {used} > "
            f"caller_budget_s ({caller_budget_s})"
        )


class BackendSettings(BaseModel):
    """Single backend settings."""

    # protected_namespaces=(): ``model_mapping`` starts with ``model_``, which
    # pydantic < 2.10 (allowed by ``pydantic>=2.5.0``) reserves and warns on.
    # Scoped to this class only; tests/test_config_unprefixed_env.py guards
    # both the scope and real BaseModel-attribute collisions
    # (T-config-unprefixed-env msg-617 / msg-622 / msg-624).
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    type: Literal[
        "vllm", "openai_compatible", "anthropic", "claude_code", "gemini", "codex", "fallback"
    ] = Field(
        default="vllm",
        description=(
            "Backend type (vllm, openai_compatible, anthropic, claude_code, "
            "gemini, codex, or fallback)"
        ),
    )
    url: str = Field(default="http://localhost:8000", description="Backend server URL")
    timeout: float = Field(default=120.0, description="Request timeout in seconds")
    connect_timeout: float = Field(default=5.0, description="Connection timeout in seconds")
    models: ModelsList = Field(
        default_factory=list,
        description="Models served by this backend (str or ModelInfo)",
    )
    api_key: str | None = Field(default=None, description="API key for authentication")
    api_key_env: str | None = Field(
        default=None, description="Environment variable name containing API key"
    )
    model_mapping: dict[str, str] = Field(
        default_factory=dict,
        description="Model name mapping (requested_name -> actual_name)",
    )
    thinking_mode: Literal["think", "no_think"] | None = Field(
        default=None,
        description=(
            "Thinking mode for Qwen models: 'think' or 'no_think'. vllm backend "
            "only. chat template の enable_thinking kwarg として送る "
            "(Qwen3 / Qwen3.5+ どちらの template も解釈する)"
        ),
    )
    reasoning_effort: Literal["low", "medium", "xhigh"] | None = Field(
        default=None,
        description=(
            "Thinking depth when thinking_mode='think'. vllm backend only. "
            "Qwen3.5+ の chat template が受け付けるのは low / medium / xhigh "
            "(既定 xhigh)。Qwen3 (2025) 世代の template は解釈せず無視するだけ "
            "なので、旧モデルへ切り戻しても無害。None は model 側の既定に従う"
        ),
    )
    default_max_tokens: int | None = Field(
        default=None,
        description=(
            "Default max output tokens applied when a request omits max_tokens. "
            "Consumed by the gemini and anthropic backends (reasoning models spend "
            "output budget on thinking, so a generous default avoids empty "
            "responses). None falls back to the backend's built-in default. "
            "Effective on /v1/chat/completions, /v1/completions, /generate and "
            "/chat. NOT effective on /v1/messages: the Anthropic-shaped "
            "converter (api/anthropic_compat.py) always sets max_tokens from "
            "its own module constant, so the backend never sees the key "
            "missing and this setting cannot apply. That predates this "
            "setting and is tracked as a separate follow-up; do not read the "
            "line above as covering /v1/messages until it is fixed."
        ),
    )
    paid_key_acknowledged: bool = Field(
        default=False,
        description=(
            "Gemini backend only: operator affirmation that api_key is a "
            "paid/billing-enabled key. Fail-closed when a key is configured "
            "(ADR-2026-05-31-14 D-4 paid-key guarantee)."
        ),
    )
    governance_gate_enabled: bool = Field(
        default=True,
        description=(
            "Gemini backend only: enforce the naysayer data-governance gate "
            "(plain generateContent only; tools / grounding / cached-content / "
            "non-text parts refused — ADR-2026-05-31-14 D-4 / ADR-15 C-2). "
            "Defaults True (fail-closed). Set false to disable the gate and let "
            "tools/non-text surfaces through — this relaxes the ADR data-"
            "governance invariant, so flip it only with explicit owner sign-off."
        ),
    )

    health_check: bool = Field(
        default=True,
        description=(
            "Include this backend in GET /health. Turn it off for backends "
            "whose probe costs more than the answer is worth: the gemini and "
            "anthropic probes each send a real inference request to a remote "
            "API, so every poll bills a call and inherits that provider's "
            "latency, and nothing here can act on the result anyway. A skipped "
            "backend is reported as 'skipped' rather than omitted -- it still "
            "serves traffic, and dropping the name would read as 'not "
            "configured'. Skipping does NOT disable the backend."
        ),
    )
    error_passthrough: bool = Field(
        default=False,
        description=(
            "When true, upstream 4xx/5xx answers are forwarded to the caller "
            "with the upstream status and body preserved, and automatic retry "
            "on rate-limit / connection / timeout is disabled for this "
            "backend. Off by default so existing tiers keep the 502-on-error "
            "behaviour. Turn it on for a tier where the caller has explicitly "
            "chosen this upstream (e.g. frontier) and needs to see the actual "
            "answer — including a safety classifier decline — rather than a "
            "gateway-flattened error message or a silently retried request. "
            "Only implemented for type 'anthropic'; setting it on any other "
            "backend type is rejected at startup rather than accepted and "
            "dropped (see ERROR_PASSTHROUGH_TYPES)."
        ),
    )

    codex: CodexSettings | None = Field(
        default=None,
        description=(
            "Required when type is 'codex' and refused on every other type "
            "(a section the factory would ignore is a config that lies)."
        ),
    )

    fallback: FallbackSettings | None = Field(
        default=None,
        description="Required when type is 'fallback' and refused on every other type.",
    )

    @model_validator(mode="after")
    def _fallback_section_matches_type(self) -> "BackendSettings":
        """Require ``fallback:`` exactly on ``type: fallback``."""
        if self.type == "fallback" and self.fallback is None:
            raise ValueError("backend type 'fallback' requires a 'fallback:' section (primary, fallback)")
        if self.type != "fallback" and self.fallback is not None:
            raise ValueError(
                f"'fallback:' section is only read by backend type 'fallback', not '{self.type}'"
            )
        return self

    @model_validator(mode="after")
    def _codex_section_matches_type(self) -> "BackendSettings":
        """Require ``codex:`` exactly on ``type: codex``; default its timeout."""
        if self.type == "codex":
            if self.codex is None:
                raise ValueError(
                    "backend type 'codex' requires a 'codex:' section "
                    "(at least codex.codex_home)."
                )
            if "timeout" not in self.model_fields_set:
                self.timeout = CODEX_DEFAULT_TIMEOUT_S
        elif self.codex is not None:
            raise ValueError(
                f"'codex:' section is only read by backend type 'codex', "
                f"not '{self.type}'; it would be accepted and ignored, so it "
                f"is refused instead."
            )
        return self

    @model_validator(mode="after")
    def _reject_unimplemented_error_passthrough(self) -> "BackendSettings":
        """Fail loud when ``error_passthrough`` is set on a type that ignores it.

        ``error_passthrough`` lives on ``BackendSettings``, i.e. every backend
        type accepts the key — but the factory only forwards it to the
        anthropic backend. Measured on every type: a config saying ``true``
        produced a backend whose ``error_passthrough`` was ``False``, with no
        exception and no warning.

        That is the same defect this branch's sibling PR deleted from the
        fallback machinery: an operator writes a setting, the gateway accepts
        it, and the promised behaviour never happens. It is refused here for
        the same reason it was refused there — a config that lies is worse
        than a config that will not load.
        """
        if self.error_passthrough and self.type not in ERROR_PASSTHROUGH_TYPES:
            supported = ", ".join(sorted(ERROR_PASSTHROUGH_TYPES))
            raise ValueError(
                f"error_passthrough is not implemented for backend type "
                f"'{self.type}' (supported: {supported}). This backend would "
                f"accept the setting and ignore it, so it is refused instead. "
                f"Remove the key from this backend, or point the tier that "
                f"needs verbatim upstream errors at a '{supported}' backend."
            )
        return self

    def get_model_names(self) -> list[str]:
        """Get list of model names for backward compatibility."""
        return [m.name for m in self.models]


class VLLMSettings(BaseModel):
    """vLLM backend settings (legacy, for single backend)."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(default="http://localhost:8000", description="vLLM server URL")
    timeout: float = Field(default=120.0, description="Request timeout in seconds")
    connect_timeout: float = Field(default=5.0, description="Connection timeout in seconds")


class TierSettings(BaseModel):
    """Tier configuration — maps a tier name to a backend and model.

    ``redact`` and ``unrouted`` are the two ingress settings of
    ADR-2026-05-31-14 §7.3 (spirrow-mindwire#482; Lexora design:
    T-naysayer-codex-backend msg-800, revised msg-802). ``redact`` has no
    default on purpose: a tier that does not say whether its traffic is
    redacted is refused at load time. The cross-tier checks (S-1..S-4) live
    on ``RoutingSettings``, where the backends are visible.
    """

    model_config = ConfigDict(extra="forbid")

    backend: str = Field(description="Backend name this tier routes to")
    redact: bool = Field(
        description=(
            "Redact credentials in this tier's request text at ingress, before "
            "any backend is chosen (ADR-14 §7.3). Required, no default. Must be "
            "true for a tier whose backend chain contains codex (S-1)."
        ),
    )
    unrouted: str | None = Field(
        default=None,
        description=(
            "Backend that answers this tier when a request lacks the "
            "'X-Mindwire-N3-Route: v1' declaration. Optional on a tier whose "
            "backend chain contains codex (S-2 was dropped on 2026-11-10: "
            "without it every request goes to the tier's backend); when set it "
            "must name a configured backend whose own chain has no codex (S-3), "
            "and it is refused on a tier without codex (S-4)."
        ),
    )
    model: str | None = Field(
        default=None,
        description="Model name to send to backend (defaults to backend's first model)",
    )
    description: str | None = Field(
        default=None, description="Human-readable tier description"
    )


class ClassifierSettings(BaseModel):
    """Task classifier settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable task classification")
    model: str | None = Field(
        default=None, description="Model to use for task classification"
    )
    backend: str | None = Field(
        default=None, description="Backend to use for task classification"
    )


class RoutingSettings(BaseModel):
    """Model routing settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable multi-backend routing")
    default_backend: str = Field(default="default", description="Default backend name")
    backends: dict[str, BackendSettings] = Field(
        default_factory=dict,
        description="Backend configurations keyed by name",
    )
    default_model_for_unknown_task: str | None = Field(
        default=None,
        description="Default model to use when task classification fails or returns unknown",
    )
    tiers: dict[str, TierSettings] = Field(
        default_factory=dict,
        description="Tier-to-backend mapping (e.g., light, medium, heavy)",
    )
    classifier: ClassifierSettings = Field(
        default_factory=ClassifierSettings,
        description="Task classifier settings",
    )

    @model_validator(mode="after")
    def _check_fallback_references(self) -> "RoutingSettings":
        """A ``fallback`` backend's ``primary`` must name a ``codex`` backend
        and its ``fallback`` a ``gemini`` backend of this config (msg-448
        B-1). Checked here, where the other backends are visible."""
        for name, backend in self.backends.items():
            if backend.type != "fallback" or backend.fallback is None:
                continue
            for role, target, wanted in (
                ("primary", backend.fallback.primary, "codex"),
                ("fallback", backend.fallback.fallback, "gemini"),
            ):
                if target is None:  # codex_only: no fallback (FallbackSettings checks the mode)
                    continue
                other = self.backends.get(target)
                if other is None:
                    raise ValueError(f"fallback backend '{name}': {role} '{target}' is not a configured backend")
                if other.type != wanted:
                    raise ValueError(
                        f"fallback backend '{name}': {role} '{target}' is type '{other.type}', "
                        f"expected '{wanted}'"
                    )
        return self

    def chain_has_codex(self, backend_name: str) -> bool:
        """True when ``backend_name`` is a ``codex`` backend or a ``fallback``
        wrapper whose primary or fallback target's chain contains one
        (msg-802 §3). An unknown name has no chain, so it answers False."""
        seen: set[str] = set()
        pending = [backend_name]
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            backend = self.backends.get(name)
            if backend is None:
                continue
            if backend.type == "codex":
                return True
            if backend.type == "fallback" and backend.fallback is not None:
                pending.append(backend.fallback.primary)
                if backend.fallback.fallback is not None:
                    pending.append(backend.fallback.fallback)
        return False

    @model_validator(mode="after")
    def _check_tier_ingress(self) -> "RoutingSettings":
        """Startup checks S-1..S-4 (T-naysayer-codex-backend msg-802 §3;
        ADR-14 §7.3 at spirrow-mindwire#482). Keyed on the backend chain,
        never on the tier's name, so a codex tier added later cannot slip
        past. Having codex in a chain is not itself a reason to refuse."""
        for tier_name, tier in self.tiers.items():
            has_codex = self.chain_has_codex(tier.backend)
            if has_codex and not tier.redact:
                raise ValueError(
                    f"tier '{tier_name}': backend chain of '{tier.backend}' contains codex, "
                    f"so 'redact' must be true (S-1)"
                )
            # S-2 is no longer required (2026-11-10, Takahito: every naysayer
            # request goes to codex, N-3 included). A codex tier without
            # ``unrouted`` sends every request to its backend, declared or not;
            # one that names ``unrouted`` keeps the old gate (S-3/S-4 below).
            if tier.unrouted is None:
                continue
            if not has_codex:
                raise ValueError(
                    f"tier '{tier_name}': 'unrouted' is set to '{tier.unrouted}' but the "
                    f"backend chain of '{tier.backend}' has no codex, so it would never "
                    f"be used (S-4)"
                )
            if tier.unrouted not in self.backends:
                raise ValueError(
                    f"tier '{tier_name}': 'unrouted' names '{tier.unrouted}', which is not "
                    f"a configured backend (S-3)"
                )
            if self.chain_has_codex(tier.unrouted):
                raise ValueError(
                    f"tier '{tier_name}': 'unrouted' names '{tier.unrouted}', whose backend "
                    f"chain contains codex (S-3)"
                )
        return self

    @model_validator(mode="after")
    def _reject_tier_backend_collisions(self) -> "RoutingSettings":
        """Refuse configs where a tier name is also declared as a backend model name.

        T-silent-routing R-1b: tier names are gateway abstractions with a 1:1
        mapping to a backend. If a tier name ``frontier`` is also declared as
        a concrete model name on some backend, ``get_backend_for_model``'s
        tier lookup wins (see ``BackendRouter.get_backend_for_model``), which
        means the model declaration is unreachable but present. Reject rather
        than accept-and-ignore.

        The stronger case — the *same tier* claimed by two different
        backends — cannot reach this validator: ``tiers`` is a ``dict[str,
        TierSettings]`` so duplicate top-level tier keys are already
        collapsed by the YAML loader (SafeLoader) into a single entry, last-
        writer-wins, before Pydantic sees the payload. R-5's strict loader
        catches that class at parse time; this validator catches the
        cross-section collision (tier name vs model name) that R-5 cannot
        see.
        """
        tier_names = set(self.tiers)
        offenders: list[tuple[str, str]] = []
        for backend_name, backend_settings in self.backends.items():
            for model_info in backend_settings.models:
                if model_info.name in tier_names:
                    offenders.append((backend_name, model_info.name))
        if offenders:
            lines = ", ".join(
                f"backend '{bn}' declares model '{mn}'" for bn, mn in offenders
            )
            raise ValueError(
                f"tier/model name collision in routing config: {lines}. "
                f"A tier name is a gateway alias and always wins over a "
                f"concrete model name at request time, so the model "
                f"declaration is unreachable. Rename either side rather "
                f"than shipping a declaration that never routes."
            )
        return self


#: The only host an S0 measurement process may bind (msg-1352 / msg-1334:
#: "127.0.0.1 だけで待ち受ける測定専用プロセス").
S0_MEASUREMENT_HOST = "127.0.0.1"


class S0GuardSettings(BaseModel):
    """The S0 measurement process's production guard (T-naysayer-tool-roundtrip-s0,
    human ruling of 2026-12-11 on msg-1365 (A), condition on msg-1352 condition 2).

    Present only in the measurement config. When set, ``lexora.s0.guard``
    polls the production Lexora's ``/v1/naysayer/status`` and, on a sign of
    a production 502 or rate limit (or when production cannot be read),
    cancels the running measurement run and refuses every later launch.
    It is not a time limit: it never looks at how long a run has taken.
    """

    model_config = ConfigDict(extra="forbid")

    production_status_url: str = Field(
        description=(
            "The production Lexora's naysayer status endpoint on the same host, "
            "e.g. http://127.0.0.1:8110/v1/naysayer/status. Loopback only."
        ),
    )
    poll_interval_s: float = Field(default=5.0, gt=0, le=60, description="Seconds between two probes.")
    probe_timeout_s: float = Field(default=5.0, gt=0, le=30, description="HTTP timeout of one probe.")
    halt_file: str = Field(
        description=(
            "File written when the guard trips. While it exists the measurement "
            "process refuses every launch, across restarts too. A second file, "
            "<halt_file>.session, is written before the first launch and removed only "
            "by a clean stop that never tripped; a start that finds it also refuses "
            "every launch. Removing either is a human decision in the thread (resume or not)."
        ),
    )

    @model_validator(mode="after")
    def _loopback_only(self) -> "S0GuardSettings":
        from urllib.parse import urlsplit

        parts = urlsplit(self.production_status_url)
        if parts.scheme != "http" or parts.hostname != S0_MEASUREMENT_HOST:
            raise ValueError(
                f"s0_guard.production_status_url must be http://{S0_MEASUREMENT_HOST}:<port>/..., "
                f"got {self.production_status_url!r}"
            )
        if parts.path != "/v1/naysayer/status":
            raise ValueError("s0_guard.production_status_url must point at /v1/naysayer/status")
        return self


class ServerSettings(BaseModel):
    """Server settings."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8001, description="Server port")


class QueueSettings(BaseModel):
    """Queue settings."""

    model_config = ConfigDict(extra="forbid")

    max_size: int = Field(default=1000, description="Maximum queue size")
    default_timeout: float = Field(default=60.0, description="Default request timeout in seconds")


class RateLimitSettings(BaseModel):
    """Rate limit settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Enable rate limiting")
    default_rate: float = Field(default=10.0, description="Default requests per second")
    default_burst: int = Field(default=20, description="Default burst size")


class SyntaxUnitsSettings(BaseModel):
    """``POST /v1/syntax/units`` (T-syntax-units-api SU-5).

    Off by default: with ``enabled`` false the route is not mounted and the path answers 404
    (``tests/syntax/test_routes.py::test_plain_start_answers_404``). Switching it on in
    production needs ADR-24 permission; this setting only makes the switch possible.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Mount POST /v1/syntax/units")


class RetrySettings(BaseModel):
    """Retry settings."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=3, description="Maximum number of retries")
    base_delay: float = Field(default=1.0, description="Base delay between retries in seconds")
    max_delay: float = Field(default=30.0, description="Maximum delay between retries in seconds")
    exponential_base: float = Field(default=2.0, description="Exponential backoff base")
    respect_retry_after: bool = Field(
        default=True, description="Respect Retry-After header from 429 responses"
    )
    max_retry_after: float = Field(
        default=60.0, description="Maximum Retry-After delay to respect in seconds"
    )


class LoggingSettings(BaseModel):
    """Logging settings."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    format: Literal["json", "console"] = Field(default="console", description="Log format")


class Settings(BaseSettings):
    """Main application settings."""

    model_config = SettingsConfigDict(
        env_prefix="LEXORA_",
        env_nested_delimiter="__",
        case_sensitive=False,
    )

    vllm: VLLMSettings = Field(default_factory=VLLMSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    queue: QueueSettings = Field(default_factory=QueueSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    decision: DecisionSettings = Field(default_factory=DecisionSettings)
    syntax_units: SyntaxUnitsSettings = Field(default_factory=SyntaxUnitsSettings)
    s0_guard: S0GuardSettings | None = Field(
        default=None,
        description="S0 measurement process only; see S0GuardSettings.",
    )

    @model_validator(mode="after")
    def _s0_flags_only_in_measurement_process(self) -> "Settings":
        """``tool_relay`` and ``progress_silence_s`` belong to the S0
        measurement process alone (msg-1336 condition 1; human ruling of
        2026-12-11: production §7.4, config and naysayer route unchanged).

        A config that sets either on any codex backend must bind
        ``127.0.0.1`` and carry ``s0_guard``; otherwise it is refused at
        load time. ``progress_silence_s`` is the run with no fixed per-run
        limit, so this keeps that run out of any process reachable from
        another host. Pinned by
        ``tests/test_s0_measurement_config.py::test_s0_flags_refused_outside_measurement_process``.
        """
        flagged = [
            name
            for name, backend in self.routing.backends.items()
            if backend.codex is not None
            and (backend.codex.tool_relay or backend.codex.progress_silence_s is not None)
        ]
        if not flagged:
            return self
        if self.server.host != S0_MEASUREMENT_HOST:
            raise ValueError(
                f"codex backend(s) {flagged} set tool_relay / progress_silence_s, which only the "
                f"S0 measurement process may do, so server.host must be {S0_MEASUREMENT_HOST!r} "
                f"(got {self.server.host!r})"
            )
        if self.s0_guard is None:
            raise ValueError(
                f"codex backend(s) {flagged} set tool_relay / progress_silence_s, which only the "
                f"S0 measurement process may do, so the config must carry 's0_guard'"
            )
        return self


def load_yaml_config(config_path: Path | None = None) -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file. If None, looks for default locations.

    Returns:
        Dictionary with configuration values.
    """
    if config_path is None:
        default_paths = [
            Path("config/lexora_config.yaml"),
            Path("lexora_config.yaml"),
            Path("/etc/lexora/config.yaml"),
        ]
        for path in default_paths:
            if path.exists():
                config_path = path
                break

    if config_path is None or not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        # Strict loader (R-5): duplicate keys in any mapping are rejected
        # rather than silently overwritten. See ``_StrictSafeLoader``. This
        # runs before Pydantic and is the only layer that can see the raw
        # text — by the time a dict reaches ``RoutingSettings``, a duplicate
        # top-level tier key (``routing.tiers.frontier`` declared twice, for
        # instance) has already been collapsed to whichever appeared last.
        return yaml.load(f, Loader=_StrictSafeLoader) or {}


def _apply_frontier_model_override(
    routing_settings: RoutingSettings, frontier_model: str
) -> None:
    """Apply ``LEXORA_FRONTIER_MODEL`` to every surface that must agree, or refuse to start.

    Two places have to say the same thing about the frontier tier:

      1. ``routing.tiers.frontier.model`` — what the router resolves at
         request time and sends upstream (drives cost tracker keying via
         D-6a).
      2. ``models[0].name`` on the backend that tier points at — what the
         ModelRegistry / ``/v1/models`` / ``/v1/models/capabilities``
         advertise as the frontier tier's concrete model.

    Site 2 is located through ``tiers["frontier"].backend``, never through a
    literal backend name. The tier name ``frontier`` *is* a literal on
    purpose — callers send ``model: "frontier"``, so it is public API — but
    the backend name behind it is an internal label the YAML picks freely
    (``TierSettings.backend`` is a required free-form string). Reading that
    name as a literal made the two updates independent, and PR #11's gate
    measured what it costs: with the tier pointed at a backend named
    ``anthropic_paid``, the tier resolved to Opus 5 while capabilities kept
    advertising Fable 5 — and with an unused backend still named
    ``frontier`` present, the override landed on that one instead,
    advertising an ID no tier could reach.

    **Both or refuse.** The earlier contract said "both or neither", but
    neither is the wrong half here: setting this variable is an operator
    saying "bill me for this model". Applying none of it bills them for the
    YAML default under the name of the model they asked for — the exact loss
    of provenance the frontier tier exists to prevent. So a config where the
    override cannot reach both sites does not start, on the same judgement
    and for the same reason as
    ``BackendSettings._reject_unimplemented_error_passthrough``: a config
    that lies is worse than a config that will not load.

    Raises:
        ValueError: if the frontier tier, its backend, or that backend's
            model list cannot be resolved. Only ever raised when
            ``LEXORA_FRONTIER_MODEL`` is set — an unset variable leaves every
            config loading exactly as before.
    """
    tier = routing_settings.tiers.get("frontier")
    if tier is None:
        known = ", ".join(sorted(routing_settings.tiers)) or "(none)"
        raise ValueError(
            f"LEXORA_FRONTIER_MODEL is set to '{frontier_model}' but this "
            f"config has no 'frontier' tier to apply it to "
            f"(routing.tiers defines: {known}). Applying it anyway could only "
            f"rewrite a backend that no tier resolves to, so startup is "
            f"refused rather than accepting the variable and ignoring it. Add "
            f"a 'frontier' tier under routing.tiers, or unset "
            f"LEXORA_FRONTIER_MODEL."
        )

    backend = routing_settings.backends.get(tier.backend)
    if backend is None:
        known = ", ".join(sorted(routing_settings.backends)) or "(none)"
        raise ValueError(
            f"LEXORA_FRONTIER_MODEL is set to '{frontier_model}' but "
            f"routing.tiers.frontier.backend names '{tier.backend}', which is "
            f"not defined in routing.backends (defined: {known}). The tier "
            f"would resolve to '{frontier_model}' while "
            f"/v1/models/capabilities kept advertising the YAML default, so "
            f"startup is refused rather than shipping that disagreement. Fix "
            f"routing.tiers.frontier.backend, or unset LEXORA_FRONTIER_MODEL."
        )

    if not backend.models:
        raise ValueError(
            f"LEXORA_FRONTIER_MODEL is set to '{frontier_model}' but backend "
            f"'{tier.backend}' (named by routing.tiers.frontier.backend) has "
            f"an empty 'models' list, so there is no advertised model ID to "
            f"swap. The tier would resolve to '{frontier_model}' while "
            f"/v1/models advertised nothing for it, so startup is refused. "
            f"Give routing.backends.{tier.backend}.models at least one entry, "
            f"or unset LEXORA_FRONTIER_MODEL."
        )

    tier.model = frontier_model
    # Preserve capability / description metadata; only swap the ID.
    backend.models[0].name = frontier_model


#: Named env variable carrying host-specific ``codex.ro_binds`` entries
#: (T-naysayer-codex-backend, human msg after msg-783: "move the host-specific
#: path out of the shared config and into the per-host deployment step").
#: ``:``-separated absolute paths, appended to every codex backend's YAML
#: ``ro_binds``. Set it in the unit's ``EnvironmentFile``.
CODEX_HOST_RO_BINDS_ENV = "LEXORA_CODEX_RO_BINDS"


def _apply_codex_host_ro_binds(routing_settings: RoutingSettings, raw: str) -> None:
    """Append ``LEXORA_CODEX_RO_BINDS`` to every codex backend, or refuse to start.

    The shared YAML holds only binds every host needs; a bind that exists
    because of how *one* host is set up (its ``/etc/resolv.conf`` being a
    symlink into ``/run``) is that host's deployment step, not the repo's.

    This is the one deliberate env surface for ``CodexSettings``. It is not
    the silent rewrite ``CodexSettings`` refuses by being a ``BaseModel``:
    the name is prefixed and explicit, the entries go through the same
    ``_restrict_sandbox_widening`` validator as YAML entries (each backend's
    ``CodexSettings`` is rebuilt), and they land in ``ro_binds``, which is
    hashed — so setting, changing or dropping the variable closes the
    verification gate until ``verify_codex`` passes under the same
    environment.

    Raises:
        ValueError: on an empty element, an element containing whitespace
            or ``#`` (an inline comment systemd would keep), or when no backend is of type
            ``codex`` (a variable that would be accepted and ignored is a
            config that lies). Only raised when the variable is non-empty.
    """
    entries = raw.split(":")
    if any(not entry.strip() for entry in entries):
        raise ValueError(
            f"{CODEX_HOST_RO_BINDS_ENV}={raw!r} has an empty element; write "
            f"':'-separated absolute paths with no leading, trailing or doubled ':'."
        )
    # PR #91 gate: systemd's EnvironmentFile keeps a trailing "# comment" in
    # the value, while a shell that sources the same file drops it, so the
    # service and verify_codex would see different binds. Whitespace and '#'
    # are refused outright instead of stripped: the value must be exactly the
    # paths, read the same way by both.
    if any(ch.isspace() or ch == "#" for entry in entries for ch in entry):
        raise ValueError(
            f"{CODEX_HOST_RO_BINDS_ENV}={raw!r} contains whitespace or '#'. systemd "
            f"EnvironmentFile does not strip a trailing comment, so put comments on "
            f"their own line and write only ':'-separated absolute paths."
        )
    codex_backends = [
        (name, backend)
        for name, backend in routing_settings.backends.items()
        if backend.type == "codex" and backend.codex is not None
    ]
    if not codex_backends:
        raise ValueError(
            f"{CODEX_HOST_RO_BINDS_ENV} is set but no routing backend is of type "
            f"'codex', so the binds would be accepted and ignored. Unset it on this host."
        )
    for _name, backend in codex_backends:
        assert backend.codex is not None
        # YAML entries first, then env entries; a path is kept once whichever
        # source (or how many times one source) names it (PR #91 gate advisory).
        merged = list(dict.fromkeys([*backend.codex.ro_binds, *entries]))
        backend.codex = CodexSettings.model_validate(
            {**backend.codex.model_dump(), "ro_binds": merged}
        )


def create_settings(config_path: Path | None = None) -> Settings:
    """Create settings from the YAML config.

    Each section's values are built from YAML and passed to ``Settings``
    as init arguments, which take precedence over the environment, so
    nested env variables (``LEXORA_<SECTION>__*``) have no effect here.
    The only env overrides are specifically named variables such as
    ``LEXORA_FRONTIER_MODEL`` and ``LEXORA_CODEX_RO_BINDS``. (Bohr msg-390 v4; docstring corrected to
    the actual behaviour, the loader itself is unchanged.)

    Args:
        config_path: Optional path to YAML config file.

    Returns:
        Settings instance.
    """
    yaml_config = load_yaml_config(config_path)

    # Build nested settings from YAML
    vllm_config = yaml_config.get("vllm", {})
    server_config = yaml_config.get("server", {})
    queue_config = yaml_config.get("queue", {})
    rate_limit_config = yaml_config.get("rate_limit", {})
    retry_config = yaml_config.get("retry", {})
    logging_config = yaml_config.get("logging", {})
    routing_config = yaml_config.get("routing", {})
    decision_config = yaml_config.get("decision", {})
    s0_guard_config = yaml_config.get("s0_guard")

    # Parse backends if provided
    routing_settings_kwargs: dict = {}
    if routing_config:
        routing_settings_kwargs["enabled"] = routing_config.get("enabled", False)
        routing_settings_kwargs["default_backend"] = routing_config.get(
            "default_backend", "default"
        )
        backends_config = routing_config.get("backends", {})
        routing_settings_kwargs["backends"] = {
            name: BackendSettings(**cfg) for name, cfg in backends_config.items()
        }
        # New fields for capabilities/classifier
        if "default_model_for_unknown_task" in routing_config:
            routing_settings_kwargs["default_model_for_unknown_task"] = routing_config[
                "default_model_for_unknown_task"
            ]
        tiers_config = routing_config.get("tiers", {})
        if tiers_config:
            routing_settings_kwargs["tiers"] = {
                name: TierSettings(**cfg) for name, cfg in tiers_config.items()
            }
        classifier_config = routing_config.get("classifier", {})
        if classifier_config:
            routing_settings_kwargs["classifier"] = ClassifierSettings(**classifier_config)

    routing_settings = (
        RoutingSettings(**routing_settings_kwargs)
        if routing_settings_kwargs
        else RoutingSettings()
    )

    # Frontier model env override (T-frontier-tier D-2).
    #
    # A verbatim `LEXORA_ROUTING__TIERS__FRONTIER__MODEL` is NOT respected
    # because `create_settings` builds `RoutingSettings(...)` above and
    # passes it as a kwarg to `Settings(...)`; pydantic-settings gives init
    # kwargs precedence over env, so a nested-delimiter env variable is
    # silently ignored (measured 2026-08-31). Rather than restructure the
    # YAML-first loader, expose the one variable the operator actually
    # wants — `LEXORA_FRONTIER_MODEL` — and apply it to both places that
    # need to agree:
    #
    #   1. `routing.tiers.frontier.model` — what the router resolves at
    #      request time (drives cost tracker keying via D-6a).
    #   2. `models[0].name` on the backend `routing.tiers.frontier.backend`
    #      names — what the ModelRegistry / `/v1/models` /
    #      `/v1/models/capabilities` surface as the frontier tier's
    #      concrete model. The backend is reached through the tier, not by
    #      the literal name `frontier`: the backend label is the YAML's to
    #      choose (see `_apply_frontier_model_override`).
    #
    # Doing only one produces an observable lie (the tier resolves to Opus
    # 5 while capabilities keep advertising Fable 5). This does both or
    # refuses to start — see the helper for why "neither" is not the
    # fallback.
    frontier_model_env = os.environ.get("LEXORA_FRONTIER_MODEL")
    if frontier_model_env:
        _apply_frontier_model_override(routing_settings, frontier_model_env)

    # Host-specific codex sandbox binds (see _apply_codex_host_ro_binds).
    codex_ro_binds_env = os.environ.get(CODEX_HOST_RO_BINDS_ENV)
    if codex_ro_binds_env:
        _apply_codex_host_ro_binds(routing_settings, codex_ro_binds_env)

    return Settings(
        vllm=VLLMSettings(**vllm_config),
        server=ServerSettings(**server_config),
        queue=QueueSettings(**queue_config),
        rate_limit=RateLimitSettings(**rate_limit_config),
        retry=RetrySettings(**retry_config),
        logging=LoggingSettings(**logging_config),
        routing=routing_settings,
        decision=DecisionSettings(**decision_config),
        s0_guard=S0GuardSettings(**s0_guard_config) if s0_guard_config is not None else None,
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance.

    Returns:
        Cached Settings instance.
    """
    return create_settings()
