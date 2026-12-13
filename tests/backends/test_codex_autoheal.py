"""``lexora.tools.codex_autoheal`` (2026-12-01): reopen codex after a timeout
latch with no sign of tool use, and otherwise say what a human must do."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from lexora.backends.codex_verification import RunRecord, ViolationRecord
from lexora.tools import codex_autoheal
from lexora.tools.codex_autoheal import (
    AUTOHEAL_PREFIX,
    MAX_AUTO_CLEARS,
    NOTIFY_AFTER,
    Outcome,
    assess,
    diagnose,
    find_sessions,
    inspect_rollout,
    report,
)
from tests.backends.test_codex import make_backend, record_pass

KILLED = datetime(2026, 11, 30, 23, 19, 47, 694282, tzinfo=timezone.utc)
TIMEOUT = timedelta(seconds=270)
SLOT_WAIT = timedelta(seconds=600)
STARTED = KILLED - TIMEOUT  # where the killed process's session began


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _line(kind: str, payload: dict[str, Any] | None = None, at: datetime = STARTED) -> str:
    return json.dumps({"timestamp": _iso(at), "type": kind, "payload": payload or {}})


def _meta(at: datetime = STARTED, provider: str = "openai") -> str:
    return _line("session_meta", {"model_provider": provider, "cli_version": "0.160.0"}, at)


#: The shape of the 2026-11-30 23:15:17Z run: prompt written, no answer ever came.
HUNG = [
    _meta(),
    _line("event_msg", {"type": "task_started"}),
    _line("response_item", {"type": "message", "role": "developer", "content": []}),
    _line("response_item", {"type": "message", "role": "user", "content": []}),
    _line("world_state", {}),
    _line("turn_context", {"model": "gpt-6.1-sol"}),
    _line("response_item", {"type": "message", "role": "user", "content": []}),
    _line("event_msg", {"type": "item_completed", "item": {"type": "UserMessage"}}),
]
#: A finished tool-free run.
ANSWERED = HUNG + [
    _line("response_item", {"type": "reasoning"}),
    _line("event_msg", {"type": "item_completed", "item": {"type": "Reasoning"}}),
    _line("event_msg", {"type": "item_completed", "item": {"type": "AgentMessage"}}),
    _line("response_item", {"type": "message", "role": "assistant", "content": []}),
    _line("token_usage_record", {}),
    _line("event_msg", {"type": "token_count"}),
    _line("event_msg", {"type": "task_complete"}),
]


def _write_session(
    sessions: Path, lines: list[str], *, local_day: datetime = STARTED, mtime: datetime | None = None, name: str = "a"
) -> Path:
    folder = sessions / local_day.strftime("%Y/%m/%d")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"rollout-{local_day.strftime('%Y-%m-%dT%H-%M-%S')}-{name}.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stamp = (mtime or STARTED + timedelta(seconds=3)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def _v(seq: int, at: datetime = KILLED, detail: list[str] | None = None, **cleared: Any) -> ViolationRecord:
    return ViolationRecord(
        seq, "codex", _iso(at), "codex-cli 0.160.0", "h", json.dumps(detail or ["aborted:timeout"]), **cleared
    )


def _r(seq: int, at: datetime = STARTED) -> RunRecord:
    return RunRecord(seq, "codex", _iso(at), "inst")


def _assess(sessions: Path, **kw: Any) -> codex_autoheal.Assessment:
    args: dict[str, Any] = dict(
        uncleared=[_v(5633)],
        unfinished=[_r(5630)],
        inflight_runs=0,
        all_violations=[],
        sessions_dir=sessions,
        codex_timeout=TIMEOUT,
        slot_wait=SLOT_WAIT,
        now=KILLED + timedelta(minutes=5),
    )
    args.update(kw)
    return assess(**args)


# ---------------------------------------------------------------------------
# Session logs
# ---------------------------------------------------------------------------


class TestInspectRollout:
    def test_the_hung_run_and_a_finished_tool_free_run_are_clean(self) -> None:
        assert inspect_rollout(HUNG) == []
        assert inspect_rollout(ANSWERED + [""]) == []

    def test_a_codex_cli_0_177_tool_free_run_is_clean(self) -> None:
        # Record sequence of a tool-free run on codex-cli 0.177.4 / gpt-6.3-astra
        # (measured 2026-12-13): 0.177.x adds one thread_settings_applied event.
        run = [
            _line("session_meta", {"model_provider": "openai", "cli_version": "0.177.4"}),
            _line("event_msg", {"type": "task_started"}),
            _line("response_item", {"type": "message", "role": "developer", "content": []}),
            _line("response_item", {"type": "message", "role": "developer", "content": []}),
            _line("response_item", {"type": "message", "role": "user", "content": []}),
            _line("world_state", {}),
            _line("turn_context", {"model": "gpt-6.3-astra"}),
            _line(
                "event_msg",
                {"type": "thread_settings_applied", "thread_settings": {"model": "gpt-6.3-astra"}},
            ),
            _line("response_item", {"type": "message", "role": "user", "content": []}),
            _line("event_msg", {"type": "item_completed", "item": {"type": "UserMessage"}}),
            _line("world_state", {}),
            _line("event_msg", {"type": "item_completed", "item": {"type": "AgentMessage"}}),
            _line("response_item", {"type": "message", "role": "assistant", "content": []}),
            _line("token_usage_record", {}),
            _line("event_msg", {"type": "token_count"}),
            _line("event_msg", {"type": "task_complete"}),
        ]
        assert inspect_rollout(run) == []

    @pytest.mark.parametrize(
        "line",
        [
            # violation 1191: the hosted browsing tool, as the rollout recorded it
            _line("response_item", {"type": "function_call", "name": "run"}),
            _line("response_item", {"type": "function_call_output"}),
            _line("response_item", {"type": "custom_tool_call", "name": "exec"}),
            _line("response_item", {"type": "web_search_call"}),
            _line("response_item", {"type": "message", "role": "system"}),
            _line("event_msg", {"type": "item_completed", "item": {"type": "Extension"}}),
            _line("event_msg", {"type": "item_completed", "item": {"type": "CommandExecution"}}),
            _line("event_msg", {"type": "item_completed"}),
            _line("event_msg", {"type": "exec_command_begin"}),
            _line("compacted", {}),
            "not json",
            "[1, 2]",
        ],
    )
    def test_anything_a_tool_free_run_never_writes_is_flagged(self, line: str) -> None:
        assert len(inspect_rollout(HUNG + [line])) == 1


class TestFindSessions:
    def test_finds_the_session_in_the_window_across_local_date_folders(self, tmp_path: Path) -> None:
        # The folder is the codex process's local date (JST: already 12-01).
        jst = STARTED + timedelta(hours=9)
        path = _write_session(tmp_path, HUNG, local_day=jst)
        found = find_sessions(tmp_path, STARTED - timedelta(seconds=10), STARTED + timedelta(seconds=5))
        assert [s.path for s in found] == [path]

    def test_ignores_verify_sessions_and_sessions_outside_the_window(self, tmp_path: Path) -> None:
        _write_session(tmp_path, [_meta(provider="lexora_verify")] + HUNG[1:], name="verify")
        _write_session(tmp_path, [_meta(at=STARTED - timedelta(seconds=30))] + HUNG[1:], name="early")
        _write_session(tmp_path, [_meta(at=STARTED + timedelta(seconds=30))] + HUNG[1:], name="late")
        _write_session(tmp_path, ["garbage"], name="broken")
        assert find_sessions(tmp_path, STARTED - timedelta(seconds=10), STARTED + timedelta(seconds=5)) == []


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


class TestAssess:
    def test_the_2026_11_30_latch_is_auto_clearable(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG)
        a = _assess(tmp_path)
        assert a.eligible and a.violation is not None and a.violation.id == 5633, a.refusals

    def test_a_run_that_waited_for_the_slot_still_matches(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG)
        assert _assess(tmp_path, unfinished=[_r(5630, STARTED - SLOT_WAIT)]).eligible

    @pytest.mark.parametrize(
        ("change", "expect"),
        [
            ({"uncleared": []}, "1 件ではない"),
            ({"uncleared": [_v(1), _v(2)]}, "1 件ではない"),
            ({"uncleared": [_v(1, detail=["item.started:command_execution"])]}, "タイムアウトではない"),
            ({"uncleared": [_v(1, detail=["aborted:signal"])]}, "タイムアウトではない"),
            ({"uncleared": [_v(1, detail=["aborted:timeout", "web_search"])]}, "タイムアウトではない"),
            ({"inflight_runs": 1}, "inflight_runs=1"),
            ({"inflight_runs": None}, "inflight_runs=None"),
            ({"unfinished": []}, "未完了の実行が 1 件ではない"),
            ({"unfinished": [_r(1), _r(2)]}, "未完了の実行が 1 件ではない"),
            ({"unfinished": [_r(1, STARTED + timedelta(seconds=30))]}, "時刻で対応しない"),
            ({"unfinished": [_r(1, STARTED - SLOT_WAIT - timedelta(seconds=30))]}, "時刻で対応しない"),
        ],
    )
    def test_each_condition_refuses_on_its_own(self, tmp_path: Path, change: dict[str, Any], expect: str) -> None:
        _write_session(tmp_path, HUNG)
        a = _assess(tmp_path, **change)
        assert not a.eligible and any(expect in r for r in a.refusals), a.refusals

    def test_no_session_log_refuses(self, tmp_path: Path) -> None:
        a = _assess(tmp_path)
        assert not a.eligible and "1 本に決まらない (0 本" in a.refusals[0]

    def test_two_candidate_session_logs_refuse(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG, name="a")
        _write_session(tmp_path, [_meta(at=STARTED + timedelta(seconds=1))] + HUNG[1:], name="b")
        assert "(2 本" in _assess(tmp_path).refusals[0]

    def test_a_session_written_after_the_kill_refuses(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG, mtime=KILLED + timedelta(seconds=30))
        assert any("止められた後にも書かれている" in r for r in _assess(tmp_path).refusals)

    def test_a_session_with_tool_use_refuses(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG + [_line("response_item", {"type": "function_call", "name": "run"})])
        a = _assess(tmp_path)
        assert not a.eligible and any("function_call" in r for r in a.refusals)

    def test_the_24_hour_limit(self, tmp_path: Path) -> None:
        _write_session(tmp_path, HUNG)
        now = KILLED + timedelta(minutes=5)
        auto = AUTOHEAL_PREFIX + "x"
        recent = [_v(i, cleared_seq=i + 100, cleared_at=_iso(now - timedelta(hours=i)), cleared_reason=auto) for i in (1, 2)]
        old = [_v(3, cleared_seq=103, cleared_at=_iso(now - timedelta(hours=25)), cleared_reason=auto)]
        human = [_v(4, cleared_seq=104, cleared_at=_iso(now - timedelta(hours=1)), cleared_reason="Takahito")]
        assert _assess(tmp_path, all_violations=old + human + recent[:1]).eligible
        a = _assess(tmp_path, all_violations=old + human + recent)
        assert not a.eligible and f"24 時間で {MAX_AUTO_CLEARS} 回" in a.refusals[0]


# ---------------------------------------------------------------------------
# One run against a real state store
# ---------------------------------------------------------------------------


def _status(reason: str | None, inflight: Any = 0, since: str | None = "2026-11-30T23:19:47.696351+00:00") -> dict[str, Any]:
    return {
        "mode": "codex" if reason is None else "unavailable",
        "fallback_since": None if reason is None else since,
        "codex": {"codex_disabled_reason": reason, "quota_hold_until": None, "inflight_runs": inflight},
    }


class StatusQueue:
    def __init__(self, *bodies: dict[str, Any] | Exception) -> None:
        self.bodies = list(bodies)

    def __call__(self, url: str, **_k: Any) -> dict[str, Any]:
        body = self.bodies.pop(0)
        if isinstance(body, Exception):
            raise body
        return body


@pytest.fixture
def verifies(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    results: list[str] = []

    async def fake(backend: Any, *a: Any, **k: Any) -> tuple[str, list[Any]]:
        result = results.pop(0)
        if result == "pass":
            record_pass(backend)
        return result, []

    monkeypatch.setattr(codex_autoheal, "verify", fake)
    return results


def _latched_backend(tmp_path: Path, rollout: list[str] | None = None) -> Any:
    """A real store holding one timeout latch and its run, and the run's session log.

    The store stamps rows with the wall clock, so the tests pass
    ``codex_timeout=0``: the killed process then started at the violation.
    """
    backend = make_backend(tmp_path)
    record_pass(backend)
    store = backend.state_store
    store.record_run_started("codex", "inst")
    v = store.record_violation("codex", json.dumps(["aborted:timeout"]), codex_version="v", config_hash="h")
    at = datetime.fromisoformat(v.at.replace("Z", "+00:00"))
    lines = rollout if rollout is not None else HUNG
    _write_session(
        Path(backend.codex_home) / "sessions",
        [_meta(at=at)] + lines[1:],
        local_day=at,
        mtime=at,
    )
    return backend


def _diagnose(backend: Any, statuses: StatusQueue, **kw: Any) -> Outcome:
    return diagnose(
        backend,
        status_url="x",
        codex_timeout=timedelta(0),
        slot_wait=SLOT_WAIT,
        now=datetime.now(timezone.utc),
        dry_run=kw.pop("dry_run", False),
        status_reader=statuses,
    )


class TestDiagnose:
    def test_open_does_nothing(self, tmp_path: Path) -> None:
        assert _diagnose(make_backend(tmp_path), StatusQueue(_status(None))).kind == "open"

    def test_heals_the_timeout_latch(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        verifies.append("pass")
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation"), _status(None)))
        assert out.kind == "healed" and out.discord and "自動で復旧しました" in out.discord
        store = backend.state_store
        assert store.uncleared_violations() == [] and store.unfinished_runs() == []
        (v,) = store.violations()
        assert v.cleared_reason is not None and v.cleared_reason.startswith(AUTOHEAL_PREFIX)
        assert verifies == []  # verify ran

    def test_dry_run_writes_nothing(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation")), dry_run=True)
        assert out.kind == "would_heal" and len(backend.state_store.uncleared_violations()) == 1

    def test_tool_use_is_left_to_a_human(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path, HUNG + [_line("response_item", {"type": "function_call"})])
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation")))
        assert out.kind == "needs_human" and "RUNBOOK §3" in out.message and "function_call" in out.message
        assert len(backend.state_store.uncleared_violations()) == 1

    def test_a_queued_request_in_flight_blocks_the_heal(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation", inflight=1)))
        assert out.kind == "needs_human" and len(backend.state_store.uncleared_violations()) == 1

    def test_a_failing_verify_is_reported(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        verifies.append("fail")
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation")))
        assert out.kind == "needs_human" and out.key.startswith("verify_failed:")

    def test_still_closed_after_a_pass_is_reported(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        verifies.append("pass")
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation"), _status("data_controls_unverified")))
        assert out.kind == "needs_human" and "RUNBOOK §8" in out.message

    def test_status_unreadable_after_the_heal_is_reported(self, tmp_path: Path, verifies: list[str]) -> None:
        backend = _latched_backend(tmp_path)
        verifies.append("pass")
        out = _diagnose(backend, StatusQueue(_status("tool_use_violation"), RuntimeError("down")))
        assert out.kind == "needs_human" and out.key.startswith("unreadable_after_heal:")

    @pytest.mark.parametrize("reason", ["quota_hold", "failure_hold"])
    def test_holds_are_waits(self, tmp_path: Path, reason: str) -> None:
        out = _diagnose(make_backend(tmp_path), StatusQueue(_status(reason)))
        assert out.kind == "wait" and "待てば自動で戻る" in out.message

    @pytest.mark.parametrize(
        ("reason", "pointer"),
        [
            ("run_unfinished", "RUNBOOK §3"),
            ("verification_stale", "codex_catalog"),
            ("data_controls_unverified", "RUNBOOK §8"),
            ("schema_outdated", "RUNBOOK §4"),
            ("something_new", "RUNBOOK §2"),
        ],
    )
    def test_other_reasons_say_what_to_do(self, tmp_path: Path, reason: str, pointer: str) -> None:
        out = _diagnose(make_backend(tmp_path), StatusQueue(_status(reason)))
        assert out.kind == "needs_human" and pointer in out.message and "人がやること" in out.message

    def test_unreadable_status(self, tmp_path: Path) -> None:
        out = _diagnose(make_backend(tmp_path), StatusQueue(RuntimeError("connection refused")))
        assert out.kind == "unreadable" and "systemctl status spirrow-lexora" in out.message


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {"board": [], "discord": []}
    monkeypatch.setattr(codex_autoheal, "put_board", lambda url, host, body: out["board"].append((host, body)))
    monkeypatch.setattr(codex_autoheal, "post_discord", lambda url, text: out["discord"].append(text))
    return out


T = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def _report(outcome: Outcome, now: datetime, state: Path, webhook: str | None = "https://hook") -> None:
    report(outcome, now=now, state_path=state, board_url="http://board", board_host="h.lexora", webhook_url=webhook)


def _human(key: str = "tool_use_violation:5633") -> Outcome:
    return Outcome("needs_human", key=key, since=None, message="naysayer 停止中 ... → 人がやること: X")


class TestReport:
    def test_board_body_meets_the_stops_contract(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        _report(_human(), T, tmp_path / "s.json")
        host, body = sent["board"][0]
        assert host == "h.lexora" and body["schema"] == 1 and body["blind"] == []
        assert body["generated_at"].endswith("Z") and isinstance(body["stale_after_seconds"], int)
        (row,) = body["stops"]
        assert row["unit"] == "lexora:naysayer" and row["next"] == "human" and row["since"].endswith("Z")
        assert "人がやること" in row["reason"]

    def test_open_reports_an_empty_set_and_forgets(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        state = tmp_path / "s.json"
        _report(_human(), T, state)
        _report(Outcome("open"), T + timedelta(minutes=5), state)
        assert sent["board"][-1][1]["stops"] == [] and sent["discord"] == []
        assert json.loads(state.read_text()) == {}

    def test_a_human_closure_goes_to_discord_once_after_it_lasts(
        self, tmp_path: Path, sent: dict[str, list[Any]]
    ) -> None:
        state = tmp_path / "s.json"
        _report(_human(), T, state)
        _report(_human(), T + NOTIFY_AFTER - timedelta(seconds=1), state)
        assert sent["discord"] == []  # a deploy or a human mid-RUNBOOK passes through this
        _report(_human(), T + NOTIFY_AFTER, state)
        _report(_human(), T + NOTIFY_AFTER + timedelta(minutes=5), state)
        assert len(sent["discord"]) == 1 and "人がやること" in sent["discord"][0]
        assert len(sent["board"]) == 4
        # the row keeps the first-seen time when the status carries none
        assert sent["board"][-1][1]["stops"][0]["since"] == "2026-12-01T00:00:00Z"

    def test_a_new_closure_is_new_news(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        state = tmp_path / "s.json"
        _report(_human("a"), T, state)
        _report(_human("a"), T + NOTIFY_AFTER, state)
        _report(_human("b"), T + NOTIFY_AFTER + timedelta(minutes=5), state)
        _report(_human("b"), T + 2 * NOTIFY_AFTER + timedelta(minutes=5), state)
        assert len(sent["discord"]) == 2

    def test_a_heal_is_sent_at_once(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        _report(Outcome("healed", message="m", discord="[Lexora naysayer] 自動で復旧しました"), T, tmp_path / "s.json")
        assert sent["discord"] == ["[Lexora naysayer] 自動で復旧しました"] and sent["board"][0][1]["stops"] == []

    def test_waits_are_shown_but_never_sent(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        state = tmp_path / "s.json"
        for i in range(4):
            _report(Outcome("wait", key="quota_hold", message="待てば自動で戻る"), T + i * NOTIFY_AFTER, state)
        assert sent["discord"] == [] and sent["board"][-1][1]["stops"][0]["next"] is None

    def test_unreadable_is_held_back_until_it_lasts(self, tmp_path: Path, sent: dict[str, list[Any]]) -> None:
        state = tmp_path / "s.json"
        out = lambda: Outcome("unreadable", key="status_unreadable", message="読めない")  # noqa: E731
        _report(out(), T, state)
        assert sent["board"] == [] and sent["discord"] == []  # a restart, most likely
        _report(out(), T + NOTIFY_AFTER, state)
        assert len(sent["board"]) == 1 and len(sent["discord"]) == 1

    def test_a_failed_discord_post_is_retried(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []

        def flaky(url: str, text: str) -> None:
            calls.append(text)
            if len(calls) == 1:
                raise OSError("network")

        monkeypatch.setattr(codex_autoheal, "put_board", lambda *a: None)
        monkeypatch.setattr(codex_autoheal, "post_discord", flaky)
        state = tmp_path / "s.json"
        _report(_human(), T, state)
        _report(_human(), T + NOTIFY_AFTER, state)
        _report(_human(), T + NOTIFY_AFTER + timedelta(minutes=5), state)
        _report(_human(), T + NOTIFY_AFTER + timedelta(minutes=10), state)
        assert len(calls) == 2

    def test_no_webhook_no_board_is_fine(self, tmp_path: Path) -> None:
        report(_human(), now=T, state_path=tmp_path / "s.json", board_url=None, board_host="h", webhook_url=None)
