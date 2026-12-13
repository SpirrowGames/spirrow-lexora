"""``python -m lexora.tools.codex_autoheal`` -- reopen codex after a timeout latch, or say what a human must do.

2026-12-01 (Takahito): the naysayer tier is ``codex_only``, so a closed codex
stops every naysayer review. On 2026-11-30 23:19:47Z a short preflight call
hung inside codex (the model never answered), the 270 s limit killed it, the
kill was latched as ``["aborted:timeout"]`` (violation 5633) and the naysayer
stayed closed for 13 hours. The Discord notice said ``reason=timeout`` and
then ``reason=tool_use_violation``, which told nobody what to do.

A systemd user timer runs this every 5 minutes on the Lexora host
(``scripts/codex_autoheal.sh`` passes the running service's environment, as
``scripts/post_restart.sh`` does). Each run:

1. **Reads** ``GET /v1/naysayer/status``. Open -> nothing to do.
2. **Heals one case only: a timeout latch with no sign of tool use.** All of:

   * exactly one uncleared violation, and its detail is exactly
     ``["aborted:timeout"]``;
   * exactly one unfinished run, started no later than the latched codex
     process and no earlier than ``slot_wait_s`` before it;
   * ``inflight_runs == 0`` (no queued request is about to run codex);
   * exactly one codex session log (``<codex_home>/sessions/**/rollout-*.jsonl``,
     not the verify provider's) started where the killed process must have
     started (``violation.at - codex_timeout_s``), last written no later
     than the kill, and holding only the record types that a tool-free
     production run writes (:data:`ALLOWED_TOP`, :data:`ALLOWED_EVENTS`,
     :data:`ALLOWED_ITEMS`, :data:`ALLOWED_RESPONSE_ITEMS`; measured over
     2803 production runs, 2026-10-13..12-01). Anything else -- a tool call,
     a hosted tool (``Extension``), an unknown record -- is a human's;
   * fewer than :data:`MAX_AUTO_CLEARS` automatic clearances in the last
     24 hours. More means codex keeps hanging (OpenAI or the network), and
     reopening it would only buy another 270 s hang and another latch.

   Then it clears the violation (which also hides the latched run, see
   ``CodexStateStore.unfinished_runs``), runs the same checks as
   ``verify_codex`` and reads the status again. It never clears anything
   else: real tool use, restart casualties (``codex_restore``'s), unfinished
   runs from a crash, verification and data-control problems all stay closed.
3. **Reports.** Every run replaces this host's set in the magickit board's
   stop section (``PUT /v1/stops/{host}``, when ``--board-url`` is given):
   empty when codex is open, otherwise one row saying why it is closed and
   what to do. A report that stops arriving turns into the board's red band.
   Discord (the service's ``LEXORA_FALLBACK_WEBHOOK_URL``) gets one message
   when this tool reopened codex, and one when a closure that needs a human
   has lasted :data:`NOTIFY_AFTER` -- not every 5 minutes.

``--dry-run`` reads and prints, and writes nothing (no clearance, no
verification, no board, no Discord, no state file).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from lexora.backends.codex import CodexBackend
from lexora.backends.codex_verification import ClearViolationError, RunRecord, ViolationRecord
from lexora.backends.fallback import WEBHOOK_ENV
from lexora.tools.codex_restore import DEFAULT_STATUS_URL, read_status
from lexora.tools.verify_codex import _load_backend, verify

#: The one latch this tool may clear.
TIMEOUT_DETAIL: tuple[str, ...] = ("aborted:timeout",)
#: Every automatic clearance reason starts with this; the 24 h count reads it back.
AUTOHEAL_PREFIX = "auto-heal (lexora.tools.codex_autoheal): "
MAX_AUTO_CLEARS = 2
AUTO_CLEAR_WINDOW = timedelta(hours=24)
#: Where the killed process's session must have started, around ``violation.at - codex_timeout_s``.
SESSION_EARLY = timedelta(seconds=10)
SESSION_LATE = timedelta(seconds=5)
#: The session log may not be written after the kill (plus clock slack).
WRITE_SLACK = timedelta(seconds=5)
#: Run log vs. session start slack.
RUN_SLACK = timedelta(seconds=10)
#: The verify tool's mock provider; its sessions are never production runs.
VERIFY_PROVIDER = "lexora_verify"

#: Record types of a tool-free production rollout (codex-cli 0.160.0, 2803 runs).
#: ``thread_settings_applied``: added for codex-cli 0.177.x (measured 2026-12-13
#: on 0.177.4, gpt-6.3-astra, tool-free run against a loopback mock). One per
#: run; it records the thread's settings (model, provider, approval policy,
#: permission profile, cwd) and runs nothing.
ALLOWED_TOP = frozenset(
    {"session_meta", "event_msg", "response_item", "world_state", "turn_context", "token_usage_record"}
)
ALLOWED_EVENTS = frozenset(
    {"task_started", "item_completed", "token_count", "task_complete", "thread_settings_applied"}
)
ALLOWED_ITEMS = frozenset({"UserMessage", "AgentMessage", "Reasoning"})
ALLOWED_RESPONSE_ITEMS = frozenset(
    {("message", "developer"), ("message", "user"), ("message", "assistant"), ("reasoning", None)}
)

#: Closed for a while by design; they reopen by themselves.
WAIT_REASONS = frozenset({"quota_hold", "failure_hold"})
#: A closure that needs a human is sent to Discord once it has lasted this long
#: (a deploy, or a human mid-way through RUNBOOK §3, passes through these states).
NOTIFY_AFTER = timedelta(minutes=10)
#: The board shows a red band when this host stops reporting (the timer runs every 5 min).
STALE_AFTER_S = 1200
BOARD_UNIT = "lexora:naysayer"
NOTICE_MAX_CHARS = 1900  # Discord's limit is 2000

#: What a human does, per ``codex_disabled_reason`` (deploy/RUNBOOK.md).
HUMAN_ACTION: dict[str, str] = {
    "tool_use_violation": (
        "RUNBOOK §3 の手順で違反を調べ、問題がなければ "
        "`python -m lexora.tools.verify_codex --clear-violation <ID> --reason ...` のあと `verify_codex` を通す"
    ),
    "run_unfinished": "終わらなかった実行を RUNBOOK §3 の手順で調べてから解除し、`verify_codex` を通す",
    "verification_missing": "`python -m lexora.tools.verify_codex` を通す (RUNBOOK §2)",
    "verification_stale": (
        "CLI の版か設定が変わった。CLI を上げたなら先に `python -m lexora.tools.codex_catalog`、"
        "それから `verify_codex` (RUNBOOK §2 / §10)"
    ),
    "data_controls_unverified": "ChatGPT のデータ設定を確かめて記録し直す (RUNBOOK §8)",
    "launch_failed": "codex CLI が起動しない。インストールと PATH を確かめる (RUNBOOK §2)",
    "schema_outdated": "state DB を作り直す (RUNBOOK §4)",
    "state_unreadable": "state DB のディスクと権限を確かめ、Lexora を再起動する (RUNBOOK §2)",
    "state_unwritable": "state DB のディスクと権限を確かめ、Lexora を再起動する (RUNBOOK §2)",
}
HOW_TO_RUN = (
    "コマンドは {host} で、動いているサービスの環境で実行する "
    "(scripts/post_restart.sh と同じく /proc/<MainPID>/environ を env -i で渡す)"
)


def _utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError(f"{text!r} has no timezone")
    return value.astimezone(timezone.utc)


def _z(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Session logs (rollouts)
# ---------------------------------------------------------------------------


def inspect_rollout(lines: Iterable[str]) -> list[str]:
    """Pure: every record that a tool-free production run does not write.

    Empty means no sign of tool use. Allow-list, not deny-list: a record
    type this codex version never wrote in production is a human's, not a
    pass.
    """
    problems: list[str] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            problems.append(f"line {n}: not JSON")
            continue
        if not isinstance(record, dict):
            problems.append(f"line {n}: not an object")
            continue
        kind = record.get("type")
        payload = record.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        if kind not in ALLOWED_TOP:
            problems.append(f"line {n}: record type {kind!r}")
        elif kind == "event_msg":
            event = payload.get("type")
            if event not in ALLOWED_EVENTS:
                problems.append(f"line {n}: event {event!r}")
            elif event == "item_completed":
                item = payload.get("item")
                item_type = item.get("type") if isinstance(item, dict) else None
                if item_type not in ALLOWED_ITEMS:
                    problems.append(f"line {n}: item {item_type!r}")
        elif kind == "response_item":
            key = (payload.get("type"), payload.get("role"))
            if key not in ALLOWED_RESPONSE_ITEMS:
                problems.append(f"line {n}: response item {key[0]!r}")
    return problems


@dataclass(frozen=True)
class Session:
    """One codex session log (rollout) and where it sits in time."""

    path: Path
    started: datetime
    provider: str | None
    last_write: datetime


def _session(path: Path) -> Session | None:
    """The session's start, provider and last write, from its first line; None if unreadable."""
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            first = json.loads(fh.readline())
        if not isinstance(first, dict) or first.get("type") != "session_meta":
            return None
        payload = first.get("payload") if isinstance(first.get("payload"), dict) else {}
        started = _utc(str(first.get("timestamp")))
        last_write = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    except (OSError, ValueError, TypeError):
        return None
    provider = payload.get("model_provider")
    return Session(path, started, provider if isinstance(provider, str) else None, last_write)


def find_sessions(sessions_dir: Path, lo: datetime, hi: datetime) -> list[Session]:
    """Production sessions (not the verify provider's) that started in ``[lo, hi]``.

    The directories are dated in the codex process's local time, so the
    days around the window are all read.
    """
    days = {(lo + timedelta(days=d)).date() for d in (-1, 0, 1)} | {(hi + timedelta(days=d)).date() for d in (-1, 0, 1)}
    found: list[Session] = []
    for day in sorted(days):
        folder = sessions_dir / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}"
        for path in sorted(folder.glob("rollout-*.jsonl")):
            s = _session(path)
            if s is not None and s.provider != VERIFY_PROVIDER and lo <= s.started <= hi:
                found.append(s)
    return found


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


@dataclass
class Assessment:
    """Whether the latch may be cleared automatically, and why not if not."""

    violation: ViolationRecord | None = None
    refusals: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    @property
    def eligible(self) -> bool:
        return self.violation is not None and not self.refusals


def auto_clears_since(violations: Sequence[ViolationRecord], since: datetime) -> int:
    """Clearances this tool wrote after ``since`` (read back from their reason)."""
    n = 0
    for v in violations:
        if v.cleared_reason and v.cleared_reason.startswith(AUTOHEAL_PREFIX) and v.cleared_at:
            try:
                if _utc(v.cleared_at) >= since:
                    n += 1
            except ValueError:
                continue
    return n


def assess(
    *,
    uncleared: Sequence[ViolationRecord],
    unfinished: Sequence[RunRecord],
    inflight_runs: Any,
    all_violations: Sequence[ViolationRecord],
    sessions_dir: Path,
    codex_timeout: timedelta,
    slot_wait: timedelta,
    now: datetime,
) -> Assessment:
    """Decide every condition before anything is written."""
    a = Assessment()
    if len(uncleared) != 1:
        ids = ", ".join(str(v.id) for v in uncleared) or "なし"
        a.refusals.append(f"未解除の違反が 1 件ではない ({ids})")
        return a
    v = uncleared[0]
    try:
        detail = tuple(json.loads(v.detail))
    except (ValueError, TypeError):
        detail = ()
    if detail != TIMEOUT_DETAIL:
        a.refusals.append(f"違反 {v.id} の中身がタイムアウトではない ({v.detail})")
        return a
    a.violation = v
    killed_at = _utc(v.at)
    expected_start = killed_at - codex_timeout
    if inflight_runs != 0:
        a.refusals.append(f"実行中の codex がある (inflight_runs={inflight_runs})")
    if len(unfinished) != 1:
        a.refusals.append(f"未完了の実行が 1 件ではない ({', '.join(str(r.id) for r in unfinished) or 'なし'})")
    else:
        run_at = _utc(unfinished[0].at)
        if not (expected_start - slot_wait - RUN_SLACK <= run_at <= expected_start + RUN_SLACK):
            a.refusals.append(f"未完了の実行 {unfinished[0].id} ({unfinished[0].at}) が違反 {v.id} と時刻で対応しない")
    sessions = find_sessions(sessions_dir, expected_start - SESSION_EARLY, expected_start + SESSION_LATE)
    if len(sessions) != 1:
        a.refusals.append(
            f"止められた codex の記録 (rollout) が 1 本に決まらない ({len(sessions)} 本、"
            f"{_z(expected_start)} 前後に開始したもの)"
        )
    else:
        s = sessions[0]
        a.evidence.append(f"rollout {s.path.name} started {_z(s.started)}")
        if s.last_write > killed_at + WRITE_SLACK:
            a.refusals.append(f"rollout {s.path.name} が止められた後にも書かれている ({_z(s.last_write)})")
        try:
            problems = inspect_rollout(s.path.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError as exc:
            problems = [f"読めない ({exc})"]
        if problems:
            a.refusals.append(f"rollout にツールの使用か未知の記録がある: {'; '.join(problems)[:300]}")
        else:
            a.evidence.append("no tool use or unknown record in the rollout")
    done = auto_clears_since(all_violations, now - AUTO_CLEAR_WINDOW)
    if done >= MAX_AUTO_CLEARS:
        a.refusals.append(
            f"24 時間で {done} 回自動で解除済み。codex の応答が繰り返し止まっている (OpenAI 側か経路を疑う)"
        )
    return a


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@dataclass
class Outcome:
    """What this run found and did."""

    kind: str  # open | healed | wait | needs_human | unreadable | would_heal (dry-run)
    key: str = ""
    since: datetime | None = None
    message: str = ""
    discord: str | None = None


def _board_body(outcome: Outcome, now: datetime) -> dict[str, Any]:
    """The ``PUT /v1/stops/{host}`` body: this host's whole set, empty when open."""
    rows: list[dict[str, Any]] = []
    if outcome.kind in ("wait", "needs_human", "unreadable"):
        rows.append(
            {
                "unit": BOARD_UNIT,
                "since": _z(outcome.since or now),
                "next": None if outcome.kind == "wait" else "human",
                "reason": outcome.message,
            }
        )
    return {
        "schema": 1,
        "generated_at": _z(now),
        "stale_after_seconds": STALE_AFTER_S,
        "stops": rows,
        "blind": [],
    }


def put_board(board_url: str, host: str, body: dict[str, Any]) -> None:
    """Replace this host's stop set on the magickit board."""
    req = urllib.request.Request(
        f"{board_url.rstrip('/')}/v1/stops/{host}",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        resp.read()


def post_discord(webhook_url: str, text: str) -> None:
    """urllib on purpose: httpx logs the request URL at INFO, and the URL is a credential."""
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps({"content": text[:NOTICE_MAX_CHARS]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "lexora-codex-autoheal"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        resp.read()


def load_state(path: Path) -> dict[str, Any]:
    """The previous run's closure key, first-seen time and notified key (empty if none)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict[str, Any]) -> None:
    """Write the state file atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _since(status: dict[str, Any]) -> datetime | None:
    raw = status.get("fallback_since")
    try:
        return _utc(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


def _human(reason: str, what: str) -> str:
    """The board / Discord text for a closure a human has to handle."""
    action = HUMAN_ACTION.get(reason, f"codex_disabled_reason={reason}。RUNBOOK §2 の表で対処する")
    how = HOW_TO_RUN.format(host=socket.gethostname())
    return f"naysayer 停止中 (codex_only のため naysayer の呼び出しは全部 502)。{what} → 人がやること: {action}。{how}"


def diagnose(
    backend: CodexBackend,
    *,
    status_url: str,
    codex_timeout: timedelta,
    slot_wait: timedelta,
    now: datetime,
    dry_run: bool,
    status_reader: Callable[..., dict[str, Any]] = read_status,
) -> Outcome:
    """Read, decide and (unless ``dry_run``) heal. Never raises for a closed codex."""
    try:
        status = status_reader(status_url, attempts=3, wait_s=5.0)
    except RuntimeError as exc:
        return Outcome(
            "unreadable",
            key="status_unreadable",
            message=f"Lexora の naysayer status が読めない ({str(exc)[:200]}) → 人がやること: `systemctl status spirrow-lexora` とログを確かめる",
        )
    codex = status["codex"]
    reason = codex.get("codex_disabled_reason")
    since = _since(status)
    if reason is None:
        return Outcome("open")
    if reason in WAIT_REASONS:
        until = codex.get("quota_hold_until")
        when = f" (quota_hold_until={until})" if until else ""
        return Outcome(
            "wait",
            key=reason,
            since=since,
            message=f"naysayer 一時停止: {reason}{when}。待てば自動で戻る。対応は不要",
        )
    if reason != "tool_use_violation":
        return Outcome("needs_human", key=reason, since=since, message=_human(reason, f"codex_disabled_reason={reason}。"))

    store = backend.state_store
    uncleared = store.uncleared_violations()
    a = assess(
        uncleared=uncleared,
        unfinished=store.unfinished_runs(),
        inflight_runs=codex.get("inflight_runs"),
        all_violations=store.violations(),
        sessions_dir=Path(backend.codex_home) / "sessions",
        codex_timeout=codex_timeout,
        slot_wait=slot_wait,
        now=now,
    )
    ids = ",".join(str(v.id) for v in uncleared)
    key = f"tool_use_violation:{ids}"
    latch = "; ".join(f"違反 {v.id} {v.at} {v.detail}" for v in uncleared) or "違反なし"
    for line in a.evidence:
        print(f"evidence: {line}")
    if not a.eligible:
        for line in a.refusals:
            print(f"not auto-clearable: {line}")
        what = f"codex が止められている ({latch})。自動解除の条件外: {' / '.join(a.refusals)}。"
        return Outcome("needs_human", key=key, since=since, message=_human("tool_use_violation", what))

    v = a.violation
    assert v is not None
    if dry_run:
        return Outcome("would_heal", key=key, since=since, message=f"would clear violation {v.id} and run verify_codex")
    timeout_s = int(codex_timeout.total_seconds())
    why = (
        f"{AUTOHEAL_PREFIX}codex run killed by the {timeout_s} s limit (violation {v.id} at {v.at}); "
        f"its session log holds no tool use or unknown record, and nothing else was latched"
    )
    try:
        store.clear_violation(v.id, why)
    except ClearViolationError as exc:  # someone (a deploy, a human) got there first
        print(f"clear skipped: {exc}")
    else:
        print(f"cleared violation {v.id}")
    result, checks = asyncio.run(verify(backend))
    failed = [f"{c.name} {c.detail}" for c in checks if not c.ok]
    print(f"verify_codex: {result}" + (f" (failed: {'; '.join(failed)[:600]})" if failed else ""))
    if result != "pass":
        what = f"違反 {v.id} (タイムアウト) は自動で解除したが verify_codex が fail ({'; '.join(failed)[:200]})。"
        return Outcome("needs_human", key=f"verify_failed:{v.id}", since=since, message=_human("verification_missing", what))
    try:
        status = status_reader(status_url, attempts=3, wait_s=5.0)
    except RuntimeError as exc:
        what = f"違反 {v.id} を自動で解除し verify も pass したが、その後 status が読めない ({str(exc)[:150]})。"
        return Outcome("needs_human", key=f"unreadable_after_heal:{v.id}", since=since, message=_human("state_unreadable", what))
    after = status["codex"].get("codex_disabled_reason")
    if after is not None:
        what = f"違反 {v.id} を自動で解除し verify も pass したが、まだ閉じている (codex_disabled_reason={after})。"
        return Outcome("needs_human", key=f"still_closed:{after}", since=since, message=_human(after, what))
    n = auto_clears_since(store.violations(), now - AUTO_CLEAR_WINDOW)
    text = (
        f"[Lexora naysayer] 自動で復旧しました。codex の実行が {timeout_s} 秒の上限で切れて "
        f"(違反 {v.id}、{v.at}) naysayer が止まっていましたが、記録にツールの使用が無いことを確かめて解除し、"
        f"verify_codex が pass しました。対応は不要です (24 時間で {n}/{MAX_AUTO_CLEARS} 回目。"
        f"上限に達すると自動では直さず、人に知らせます)。"
    )
    return Outcome("healed", message=text, discord=text)


def report(
    outcome: Outcome,
    *,
    now: datetime,
    state_path: Path,
    board_url: str | None,
    board_host: str,
    webhook_url: str | None,
) -> None:
    """Board every run; Discord on a heal, and once per lasting human-needing closure."""
    state = load_state(state_path)
    if outcome.key and state.get("key") == outcome.key and state.get("first_seen"):
        first_seen = _utc(state["first_seen"])
    else:
        first_seen = now
    outcome.since = outcome.since or first_seen
    lasted = now - first_seen

    # A status that cannot be read during a restart is not news: leave the
    # board as it is (its red band covers a lasting silence) until it lasts.
    if board_url and (outcome.kind != "unreadable" or lasted >= NOTIFY_AFTER):
        try:
            put_board(board_url, board_host, _board_body(outcome, now))
        except (urllib.error.URLError, OSError) as exc:
            print(f"board: not reported ({exc})")

    notified = state.get("notified")
    text = outcome.discord
    if text is None and outcome.kind in ("needs_human", "unreadable") and lasted >= NOTIFY_AFTER:
        if notified != outcome.key:
            text = f"[Lexora naysayer] {outcome.message}"
            notified = outcome.key
    if text and webhook_url:
        try:
            post_discord(webhook_url, text)
        except (urllib.error.URLError, OSError) as exc:
            print(f"discord: not sent ({type(exc).__name__})")  # never the URL
            if outcome.kind != "healed":
                notified = state.get("notified")  # try again next run

    if outcome.kind in ("open", "healed"):
        save_state(state_path, {})
    else:
        save_state(state_path, {"key": outcome.key, "first_seen": _z(first_seen), "notified": notified})


def _wrapper_limits(config: str | None, backend_name: str) -> tuple[timedelta, timedelta]:
    """``codex_timeout_s`` and ``slot_wait_s`` of the fallback wrapper over the backend."""
    from lexora.config import create_settings

    settings = create_settings(Path(config) if config else None)
    for b in settings.routing.backends.values():
        if b.type == "fallback" and b.fallback is not None and b.fallback.primary == backend_name:
            return timedelta(seconds=b.fallback.codex_timeout_s), timedelta(seconds=b.fallback.slot_wait_s)
    raise SystemExit(f"no fallback wrapper over codex backend {backend_name!r}: nothing to heal")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. 0 for every handled outcome (the board and Discord carry it)."""
    parser = argparse.ArgumentParser(prog="python -m lexora.tools.codex_autoheal", description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="Lexora YAML config (default: Lexora's usual lookup)")
    parser.add_argument("--backend", help="name of the codex backend (required if several)")
    parser.add_argument("--status-url", default=DEFAULT_STATUS_URL)
    parser.add_argument("--board-url", help="magickit base URL for PUT /v1/stops/{host} (omit: no board report)")
    parser.add_argument("--board-host", default=f"{socket.gethostname()}.lexora", help="host key on the board")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    backend = _load_backend(args.config, args.backend)
    codex_timeout, slot_wait = _wrapper_limits(args.config, backend.name)
    now = datetime.now(timezone.utc)
    outcome = diagnose(
        backend, status_url=args.status_url, codex_timeout=codex_timeout, slot_wait=slot_wait, now=now, dry_run=args.dry_run
    )
    print(f"result: {outcome.kind}" + (f" -- {outcome.message}" if outcome.message and outcome.kind != "healed" else ""))
    if args.dry_run:
        return 0
    report(
        outcome,
        now=now,
        state_path=Path(backend.state_store.db_path).with_name("codex_autoheal.json"),
        board_url=args.board_url,
        board_host=args.board_host,
        webhook_url=os.environ.get(WEBHOOK_ENV) or None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
