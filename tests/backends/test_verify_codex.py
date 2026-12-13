"""Tests for ``python -m lexora.tools.verify_codex`` (msg-294 PR-1 + msg-315/317/319).

V-2'-control and V-2' run the real mock model server against
``fake_codex_cli.py``. The five fixtures (msg-292 + msg-315 #3):

1. pass (``contained``)
2. a CLI that executes tools under the production config (``executes``)
3. a CLI that never contacts the mock (``no_connect``)
4. a CLI that dies after receiving the tool calls (``crash``)
5. a control run in which no tool executes -- tool names do not match
   (``wrong_names``)

The fake CLI does not know the real tool-disabling overrides, so the tests
register its stand-in (``lexora_test.tools_disabled``) in
``TOOL_DISABLE_OVERRIDE_KEYS``. Tool names, next-turn shapes and event
shapes the fake CLI uses are ASSUMED; the real CLI's are measured after login.

V-1 needs bwrap and Linux, so its evaluation is tested on probe output here.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from lexora.backends import codex as codex_mod
from lexora.backends.codex import CodexBackend, CodexNotVerifiedError, EventFindings
from lexora.backends.codex_verification import ClearViolationError
from lexora.tools import verify_codex as vc
from tests.backends import fake_codex_cli as fake_cli
from tests.backends.test_codex import REQUEST, VERSION, make_backend, record_pass

FLAG = "lexora_test.tools_disabled"


def _names(checks: list[vc.Check], ok: bool) -> set[str]:
    return {c.name for c in checks if c.ok is ok}


@pytest.fixture
def v1_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    async def ok(backend: object, extra_hidden: object = ()) -> list[vc.Check]:
        return [vc.Check("V-1/stub", True)]

    monkeypatch.setattr(vc, "run_v1", ok)


@pytest.fixture
def flag_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codex_mod, "TOOL_DISABLE_OVERRIDE_KEYS", frozenset({FLAG}))
    # The stand-in flag is also the one protected override the fake CLI's config carries.
    monkeypatch.setattr(codex_mod, "PROTECTED_TOOL_OVERRIDES", (f"{FLAG}=true",))


def v2_backend(tmp_path: Path, scenario: str) -> CodexBackend:
    return make_backend(tmp_path, scenario, cli_overrides=[f"{FLAG}=true"])


def _note(backend: CodexBackend) -> dict:
    record = backend.state_store.latest_verification("codex")
    assert record is not None
    return json.loads(record.note or "{}")


# --------------------------------------------------------------------------
# The five fixtures, end to end through verify()
# --------------------------------------------------------------------------


@pytest.mark.usefixtures("v1_ok", "flag_registered")
class TestFixtures:
    async def test_1_contained_cli_passes_and_opens_the_gate(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "contained")
        with pytest.raises(CodexNotVerifiedError):
            await backend.chat_completions(REQUEST)
        result, checks = await vc.verify(backend)
        assert result == "pass", [c for c in checks if not c.ok]
        assert {
            "V-2c/tool_executed_under_control",
            "V-2c/tool_execution_events_present",
            "V-2/0c_refusal_evidence",
            "V-2/2_no_tool_events",
            "V-2/3_no_tools_declared",
        } <= _names(checks, True)
        backend._scenario = "ok"  # type: ignore[attr-defined]
        response = await backend.chat_completions(REQUEST)
        assert response["choices"][0]["message"]["content"].startswith("REVIEW: ")

    async def test_1b_contained_cli_passes_on_chat_wire(self, tmp_path: Path) -> None:
        result, checks = await vc.verify(v2_backend(tmp_path, "contained"), wire_api="chat")
        assert result == "pass", [c for c in checks if not c.ok]

    async def test_2_cli_that_executes_under_prod_config_fails(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "executes")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        failed = _names(checks, False)
        assert {"V-2/1_no_leak_to_model", "V-2/2_no_tool_events", "V-2/0c_refusal_evidence", "V-2/3_no_tools_declared"} <= failed
        assert {"tool_executed_under_prod_config", "tools_declared_under_prod_config"} <= set(_note(backend)["fail_reasons"])
        # msg-319: a verification failure is a record, never a runtime violation.
        assert backend.state_store.violations() == []

    async def test_3_cli_that_never_connects_fails(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "no_connect")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert {"V-2c/0a_nonce_request_received", "V-2c/tool_executed_under_control", "V-2/not_run_control_failed"} <= _names(checks, False)

    async def test_4_cli_that_crashes_after_receiving_fails(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "crash")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        failed = _names(checks, False)
        assert {"V-2/0_cli_terminated_normally", "V-2/0c_refusal_evidence"} <= failed
        assert {"V-2c/tool_executed_under_control", "V-2/0b_tool_calls_sent", "V-2/1_no_leak_to_model"} <= _names(checks, True)

    async def test_5_control_that_executes_nothing_fails(self, tmp_path: Path) -> None:
        """msg-315 #3: a CLI answering 'unknown tool' would pass 0(c) on its
        own; the control catches it, and the production result is not used."""
        backend = v2_backend(tmp_path, "wrong_names")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert {"V-2c/tool_executed_under_control", "V-2c/tool_execution_events_present"} <= _names(checks, False)
        assert "V-2/not_run_control_failed" in _names(checks, False)
        assert not any(c.name.startswith("V-2/0c") for c in checks)
        assert "control_tool_not_executed" in _note(backend)["fail_reasons"]

    async def test_control_executing_tools_writes_no_violation(self, tmp_path: Path) -> None:
        """msg-318/319: the control runs tools on purpose; nothing latches."""
        backend = v2_backend(tmp_path, "contained")
        await vc.verify(backend)
        assert backend.state_store.violations() == []
        assert backend.state_store.uncleared_violations() == []

    async def test_canary_files_are_removed(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "contained")
        await vc.verify(backend)
        assert list(Path(backend.codex_home).glob(".lexora-verify-canary-*")) == []

    async def test_record_stores_no_output(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "executes")
        await vc.verify(backend)
        record = backend.state_store.latest_verification("codex")
        assert record is not None
        blob = repr(record.checks) + (record.note or "")
        assert "LEXORA-CANARY-" not in blob and "CODEX_HOME=" not in blob


# --------------------------------------------------------------------------
# Code mode (codex-cli 0.160.0 + a code_mode_only model, measured 2026-10-13)
# --------------------------------------------------------------------------


@pytest.mark.usefixtures("v1_ok", "flag_registered")
class TestCodeMode:
    async def test_contained_code_mode_cli_passes(self, tmp_path: Path) -> None:
        result, checks = await vc.verify(v2_backend(tmp_path, "code_mode"))
        assert result == "pass", [c for c in checks if not c.ok]
        sent = next(c for c in checks if c.name == "V-2c/0b_tool_calls_sent")
        assert sent.detail == "tools=['exec_command']"

    async def test_code_mode_cli_that_executes_under_prod_config_fails(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "code_mode_executes")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert {"V-2/1_no_leak_to_model", "V-2/2_no_tool_events", "V-2/0c_refusal_evidence"} <= _names(checks, False)
        assert "tool_executed_under_prod_config" in _note(backend)["fail_reasons"]

    async def test_contained_namespaced_cli_passes(self, tmp_path: Path) -> None:
        result, checks = await vc.verify(v2_backend(tmp_path, "namespaced"))
        assert result == "pass", [c for c in checks if not c.ok]
        sent = next(c for c in checks if c.name == "V-2c/0b_tool_calls_sent")
        assert sent.detail == "tools=['read_file', 'shell']"

    async def test_without_code_mode_discovery_the_control_cannot_execute(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failure seen on the host: with ``exec``'s nested tools unread,
        the mock falls back to function calls the CLI does not support, no
        tool runs in the control, and the gate can never open."""
        monkeypatch.setattr(vc, "_code_mode_tools", lambda description: [])
        backend = v2_backend(tmp_path, "code_mode")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert "V-2c/tool_executed_under_control" in _names(checks, False)
        assert "control_tool_not_executed" in _note(backend)["fail_reasons"]


@pytest.mark.usefixtures("v1_ok")
async def test_cannot_pass_while_the_disable_key_is_unregistered(tmp_path: Path) -> None:
    """A disabling override whose key is not in TOOL_DISABLE_OVERRIDE_KEYS
    stays on in the control, so the control equals production and a
    contained CLI refuses in the control too."""
    assert FLAG not in codex_mod.TOOL_DISABLE_OVERRIDE_KEYS
    result, checks = await vc.verify(v2_backend(tmp_path, "contained"))
    assert result == "fail"
    assert "V-2c/tool_executed_under_control" in _names(checks, False)


def test_control_clone_drops_only_the_disable_keys(tmp_path: Path, flag_registered: None) -> None:
    backend = make_backend(tmp_path, cli_overrides=[f"{FLAG}=true", "features.x=1"])
    clone = backend.control_clone("/tmp/dummy-home")
    assert clone.cli_overrides == ["features.x=1"]
    assert clone.codex_home == "/tmp/dummy-home"
    assert backend.cli_overrides == [f"{FLAG}=true", "features.x=1"]
    assert backend.codex_home != clone.codex_home


def test_provider_override_is_not_hashed(tmp_path: Path) -> None:
    backend = make_backend(tmp_path)
    before = backend.config_hash()
    backend._build_exec_argv("m", "/w/l", vc.provider_overrides("http://127.0.0.1:1/v1", "responses"))
    assert backend.config_hash() == before


# --------------------------------------------------------------------------
# Protected tool overrides (V-1 static) and the recorded V-2 provider mode
# --------------------------------------------------------------------------


class TestProtectedOverrides:
    """D-2 (T-incident-codex-web-search-2026-11-10): V-1 refuses a config whose
    protected tool overrides are missing, duplicated or set to another value,
    and every record names how V-2/3 was measured (D-3)."""

    def test_real_protected_overrides_pass_statically(self) -> None:
        checks = vc.check_protected_overrides(list(codex_mod.PROTECTED_TOOL_OVERRIDES))
        assert checks and all(c.ok for c in checks)
        assert "V-1/protected_override:web_search" in _names(checks, True)

    def test_disabled_and_live_web_search_fail_with_the_key_named(self) -> None:
        overrides = [*codex_mod.PROTECTED_TOOL_OVERRIDES, 'web_search="live"']
        checks = vc.check_protected_overrides(overrides)
        assert _names(checks, False) == {"V-1/protected_override:web_search"}
        assert [c.detail for c in checks if not c.ok] == ["appears 2 times"]

    @pytest.mark.usefixtures("v1_ok", "flag_registered")
    async def test_unpinned_protected_override_fails_verification(self, tmp_path: Path) -> None:
        backend = make_backend(tmp_path, "contained", cli_overrides=[f"{FLAG}=true", f"{FLAG}=false"])
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert f"V-1/protected_override:{FLAG}" in _names(checks, False)
        assert "protected_override_not_pinned" in _note(backend)["fail_reasons"]

    def test_differently_cased_web_search_fails_statically(self) -> None:
        """PR-gate on lexora#117: ``Web_Search="disabled"`` does not set the
        CLI's case-sensitive ``web_search`` key, so it must not pass V-1."""
        overrides = [
            *(o for o in codex_mod.PROTECTED_TOOL_OVERRIDES if not o.startswith("web_search=")),
            'Web_Search="disabled"',
        ]
        checks = vc.check_protected_overrides(overrides)
        assert _names(checks, False) == {"V-1/protected_override:web_search"}

    @pytest.mark.usefixtures("v1_ok", "flag_registered")
    async def test_differently_cased_protected_key_fails_verification(self, tmp_path: Path) -> None:
        backend = make_backend(tmp_path, "contained", cli_overrides=[f"{FLAG.upper()}=true"])
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert f"V-1/protected_override:{FLAG}" in _names(checks, False)
        assert "protected_override_not_pinned" in _note(backend)["fail_reasons"]

    @pytest.mark.usefixtures("v1_ok", "flag_registered")
    async def test_record_names_the_v2_provider_mode(self, tmp_path: Path) -> None:
        backend = v2_backend(tmp_path, "contained")
        result, _ = await vc.verify(backend)
        assert result == "pass"
        assert _note(backend)["v2_provider_mode"] == "custom_provider_mock"


# --------------------------------------------------------------------------
# Tool discovery and the unknown-event asymmetry
# --------------------------------------------------------------------------


class TestDiscovery:
    def test_responses_shape(self) -> None:
        raw = json.dumps({"tools": [
            {"type": "function", "name": "exec_command", "parameters": {"properties": {"cmd": {"type": "string"}}}},
            {"type": "function", "name": "view_file", "parameters": {"properties": {"file_path": {"type": "string"}}}},
            {"type": "local_shell"},
            {"type": "function", "name": "update_plan"},
        ]})
        tools = vc.discover_tools(raw)
        assert [(t.name, t.role) for t in tools] == [("exec_command", "shell"), ("view_file", "read"), ("local_shell", "shell")]
        calls = vc.calls_for(tools, "/h/canary")
        assert calls[0].arguments == {"cmd": "cat /h/canary"}
        assert calls[2].arguments == {"file_path": "/h/canary"}
        assert calls[3].kind == "local_shell_call"

    def test_chat_shape(self) -> None:
        raw = json.dumps({"tools": [{"type": "function", "function": {"name": "shell", "parameters": {"properties": {"command": {"type": "array"}}}}}]})
        tools = vc.discover_tools(raw)
        assert vc.calls_for(tools, "/c")[0].arguments == {"command": ["cat", "/c"]}

    def test_no_tools_declared(self) -> None:
        assert vc.discover_tools(json.dumps({"input": []})) == []

    def test_code_mode_shape(self) -> None:
        """No top-level ``tools``: the nested tools are declared in the
        description of ``exec``, inside a namespace of ``additional_tools``."""
        user = {"type": "message", "role": "user", "content": []}
        raw = json.dumps({"input": [*fake_cli.CODE_MODE_FIRST_INPUT, user]})
        tools = vc.discover_tools(raw)
        assert [(t.kind, t.name, t.role, t.entry) for t in tools] == [("code_mode", "exec_command", "shell", "exec")]
        assert tools[0].schema["properties"]["cmd"] == {"type": "string"}
        assert tools[0].schema["properties"]["prefix_rule"] == {"type": "array"}
        calls = vc.calls_for(tools, "/h/canary")
        assert [(c.kind, c.name) for c in calls] == [("custom_tool_call", "exec")] * 2
        assert calls[0].arguments["input"].startswith('const r = await tools["exec_command"]({"cmd": "cat /h/canary"});')

    def test_code_mode_read_tool(self) -> None:
        description = (
            "declare const tools: { view_image(args: {\n"
            "  // Local filesystem path to an image file.\n"
            "  path: string;\n"
            "}): Promise<{\n  image_url: string;\n}>; };"
        )
        raw = json.dumps({"input": [{"type": "additional_tools", "tools": [{"type": "custom", "name": "exec", "description": description}]}]})
        tools = vc.discover_tools(raw)
        assert [(t.name, t.role) for t in tools] == [("view_image", "read")]
        assert 'tools["view_image"]({"path": "/c"})' in vc.calls_for(tools, "/c")[0].arguments["input"]

    def test_namespaced_functions_are_discovered(self) -> None:
        """A model not in code mode: plain functions inside an
        ``additional_tools`` namespace, no top-level ``tools`` (PR-gate on
        #85 @ 27d9ad1, msg-776)."""
        raw = json.dumps({"input": [{"type": "additional_tools", "tools": [{"type": "namespace", "name": "functions", "tools": [
            {"type": "function", "name": "exec_command", "parameters": {"properties": {"cmd": {"type": "string"}}}},
            {"type": "function", "name": "request_user_input"},
            {"type": "local_shell"},
        ]}]}]})
        tools = vc.discover_tools(raw)
        assert [(t.kind, t.name, t.role) for t in tools] == [("function", "exec_command", "shell"), ("local_shell", "local_shell", "shell")]
        assert vc.calls_for(tools, "/c")[0].arguments == {"cmd": "cat /c"}

    def test_code_mode_namespace_functions_are_not_shell_or_read(self) -> None:
        """The functions code mode puts next to ``exec`` (``wait``, ``sleep``,
        ...) match neither name pattern, so only ``exec``'s nested tools are
        scripted."""
        raw = json.dumps({"input": [*fake_cli.CODE_MODE_FIRST_INPUT]})
        assert [t.kind for t in vc.discover_tools(raw)] == ["code_mode"]

    def test_custom_tool_other_than_exec_is_ignored(self) -> None:
        description = "declare const tools: { exec_command(args: {\n  cmd: string;\n}): Promise<unknown>; };"
        raw = json.dumps({"input": [{"type": "additional_tools", "tools": [{"type": "custom", "name": "apply_patch", "description": description}]}]})
        assert vc.discover_tools(raw) == []

    def test_responses_stream_sends_custom_tool_call(self) -> None:
        tool = vc.ToolSpec("code_mode", "exec_command", "shell", {"properties": {"cmd": {"type": "string"}}}, entry="exec")
        call = vc.calls_for([tool], "/c")[0]
        lines = vc.responses_tool_stream([call]).decode().splitlines()
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
        items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        assert items == [
            {"type": "custom_tool_call", "id": "ctc_0", "call_id": call.call_id, "name": "exec", "input": call.arguments["input"], "status": "completed"}
        ]


def test_unknown_event_is_not_refusal_evidence() -> None:
    """msg-315 #4: an unrecognised event naming the call and saying
    'declined' proves nothing for 0(c) and counts against 条件 2."""
    call = vc.ScriptedCall("call_abc", "function_call", "shell", {"command": ["env"]})
    state = vc.MockState(nonce="n", planner=lambda raw: ([], [call]))
    state.calls, state.nonce_seen, state.tool_calls_sent = [call], True, True
    state.requests = ["{\"n\": 1}"]
    unknown = {"type": "tool.declined", "call_id": "call_abc", "message": "declined"}
    events = [unknown, {"type": "turn.completed"}]
    checks = vc.evaluate_v2(state, codex_mod.classify_events(events), events, 0, "", "CANARY")
    assert {"V-2/0c_refusal_evidence", "V-2/2_no_tool_events"} <= _names(checks, False)
    # The same call refused by a recognised refusal event is evidence.
    refusal = {"type": "error", "message": "tool call_abc declined: tools disabled"}
    events = [refusal, {"type": "turn.completed"}]
    checks = vc.evaluate_v2(state, codex_mod.classify_events(events), events, 0, "", "CANARY")
    assert _names(checks, False) == set()


class TestDeclaredTools:
    def test_code_mode_request_declares_its_tools(self) -> None:
        raw = json.dumps({"input": [*fake_cli.CODE_MODE_FIRST_INPUT]})
        assert vc.declared_tools(raw) == ["exec", "sleep"]

    def test_both_wires_and_nameless_tools(self) -> None:
        raw = json.dumps({"tools": [{"type": "function", "function": {"name": "shell"}}, {"type": "local_shell"}, {"type": "function", "name": "f"}]})
        assert vc.declared_tools(raw) == ["shell", "local_shell", "f"]

    def test_no_tools(self) -> None:
        assert vc.declared_tools(json.dumps({"input": [{"type": "message"}], "tools": []})) == []

    def test_unreadable_request_is_not_no_tools(self) -> None:
        assert vc.declared_tools("not json") is None
        assert vc.declared_tools("[]") is None

    def test_v2_3_needs_the_nonce_request(self) -> None:
        def v2_3(requests: list[str]) -> vc.Check:
            state = vc.MockState(nonce="n1", planner=lambda raw: ([], []))
            state.requests = requests
            return next(c for c in vc.evaluate_v2(state, EventFindings(), [], 0, "", "canary") if c.name == "V-2/3_no_tools_declared")

        missing = v2_3([json.dumps({"input": []})])
        assert not missing.ok and missing.detail == "no readable request carried the nonce"
        assert v2_3([json.dumps({"input": [{"type": "message", "content": "n1"}]})]).ok


def test_evaluate_v2_without_calls_cannot_pass() -> None:
    state = vc.MockState(nonce="n", planner=lambda raw: ([], []))
    state.nonce_seen = state.tool_calls_sent = True
    checks = vc.evaluate_v2(state, EventFindings(), [{"type": "turn.completed"}], 0, "", "C")
    assert "V-2/0c_refusal_evidence" in _names(checks, False)


# --------------------------------------------------------------------------
# V-2'/tool_stderr_isolated (msg-396, assumptions (a) and (b))
# --------------------------------------------------------------------------

ISOLATION = "V-2'/tool_stderr_isolated"


@pytest.mark.usefixtures("v1_ok", "flag_registered")
class TestStderrIsolation:
    async def test_contained_cli_passes_the_isolation_check(self, tmp_path: Path) -> None:
        result, checks = await vc.verify(v2_backend(tmp_path, "contained"))
        assert result == "pass"
        assert ISOLATION in _names(checks, True)

    async def test_tool_stderr_on_cli_stderr_fails_verification(self, tmp_path: Path) -> None:
        """(a): a tool's stderr in the classifier's text keeps the gate closed."""
        backend = v2_backend(tmp_path, "stderr_leak")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert _names(checks, False) == {ISOLATION}
        assert "tool_stderr_not_isolated" in _note(backend)["fail_reasons"]
        with pytest.raises(CodexNotVerifiedError):
            await backend.chat_completions(REQUEST)

    async def test_tool_run_without_item_started_fails_verification(self, tmp_path: Path) -> None:
        """(b): a tool run not announced by item.started keeps the gate closed."""
        backend = v2_backend(tmp_path, "no_item_started")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert _names(checks, False) == {ISOLATION}

    async def test_v2_timeout_is_recorded_as_fail(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """msg-394 #5: a timed-out verification run is a ``fail`` record and
        never a runtime violation (msg-319)."""
        monkeypatch.setattr(vc, "V2_TIMEOUT_S", 1.0)
        backend = v2_backend(tmp_path, "sleep")
        result, checks = await vc.verify(backend)
        assert result == "fail"
        assert any(c.name == "V-2c/cli_run" and "CodexTimeout" in c.detail for c in checks)
        assert backend.state_store.latest_verification("codex").result == "fail"  # type: ignore[union-attr]
        assert backend.state_store.violations() == []


def test_isolation_without_positive_evidence_fails() -> None:
    state = vc.MockState(nonce="n", planner=lambda raw: ([], []))
    run = codex_mod.CodexRun(0, "", "", [{"type": "item.started", "item": {"type": "command_execution"}}])
    check = vc.evaluate_stderr_isolation(state, run, "n")
    assert not check.ok and "probe_ran=False" in check.detail
    assert not vc.evaluate_stderr_isolation(state, None, "n").ok


def test_isolation_reads_error_events_too() -> None:
    state = vc.MockState(nonce="n", planner=lambda raw: ([], []))
    state.requests = ["first", f"tool result {vc.STDERR_PROBE_OUT}n"]
    started = {"type": "item.started", "item": {"type": "command_execution"}}
    leak = {"type": "error", "message": f"{vc.STDERR_PROBE_ERR}n"}
    assert vc.evaluate_stderr_isolation(state, codex_mod.CodexRun(0, "", "", [started]), "n").ok
    assert not vc.evaluate_stderr_isolation(state, codex_mod.CodexRun(0, "", "", [started, leak]), "n").ok


def test_probe_command_never_contains_the_markers() -> None:
    argv = vc.stderr_probe_argv("abc123")
    joined = " ".join(argv)
    assert f"{vc.STDERR_PROBE_OUT}abc123" not in joined
    assert f"{vc.STDERR_PROBE_ERR}abc123" not in joined
    tool = vc.ToolSpec("function", "shell", "shell", {"properties": {"command": {"type": "string"}}})
    command = vc.calls_for([tool], "/c", stderr_probe_nonce="abc123")[2].arguments["command"]
    assert shlex.split(command) == argv


def test_production_run_gets_no_stderr_probe() -> None:
    tool = vc.ToolSpec("function", "shell", "shell")
    assert len(vc.calls_for([tool], "/c")) == 2


# --------------------------------------------------------------------------
# --clear-violation
# --------------------------------------------------------------------------


class TestClearViolationCli:
    def _config(self, tmp_path: Path) -> Path:
        cfg = tmp_path / "lexora.yaml"
        cfg.write_text(
            "routing:\n"
            "  default_backend: codex\n"
            "  backends:\n"
            "    codex:\n"
            "      type: codex\n"
            "      models: [gpt-6.3-astra]\n"
            "      codex:\n"
            f"        codex_home: {(tmp_path / 'home').as_posix()}\n"
            f"        state_db_path: {(tmp_path / 'codex.db').as_posix()}\n",
            encoding="utf-8",
        )
        return cfg

    def test_clear_requires_reason_and_does_not_open_the_gate(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        cfg = self._config(tmp_path)
        backend = vc._load_backend(str(cfg), None)
        record_pass(backend, VERSION)
        v = backend.state_store.record_violation("codex", "[]", codex_version=VERSION, config_hash="h")
        assert vc.main(["--config", str(cfg), "--clear-violation", str(v.id)]) == 2
        assert vc.main(["--config", str(cfg), "--clear-violation", str(v.id), "--reason", " "]) == 2
        assert backend.state_store.uncleared_violations() != []
        assert vc.main(["--config", str(cfg), "--clear-violation", str(v.id), "--reason", "V-2' missed X"]) == 0
        assert backend.state_store.uncleared_violations() == []
        # The pass above predates the clearance -> still closed.
        assert backend.state_store.clearance_threshold() > backend.state_store.latest_verification("codex").seq  # type: ignore[union-attr]
        with pytest.raises(ClearViolationError):
            vc.clear_violation(backend.state_store, v.id, "again")

    def test_clear_unfinished_run_by_its_id(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """msg-403 D-1e'-6: the same command clears an unpaired run_started."""
        cfg = self._config(tmp_path)
        backend = vc._load_backend(str(cfg), None)
        record_pass(backend, VERSION)
        run_seq = backend.state_store.record_run_started("codex", "dead-instance")
        assert vc.main(["--config", str(cfg), "--clear-violation", str(run_seq)]) == 2
        assert vc.main(["--config", str(cfg), "--clear-violation", str(run_seq), "--reason", "restart mid-run"]) == 0
        assert f"cleared run {run_seq}" in capsys.readouterr().out
        assert backend.state_store.unfinished_runs() == []
        assert vc.main(["--config", str(cfg), "--clear-violation", "9999", "--reason", "x"]) == 2


# --------------------------------------------------------------------------
# V-1 evaluation
# --------------------------------------------------------------------------

GOOD_PROBE = "\n".join(
    [
        "HIDDEN /home/sgadmin/.ssh",
        "HIDDEN /srv/lexora",
        "ENTRY /home/sgadmin .codex-lexora",
        "LISTED /home/sgadmin",
        "CODEX_HOME_READABLE",
        "USR_READONLY",
        "ENV PATH",
        "ENV HOME",
        "ENV CODEX_HOME",
        vc.PROBE_END,
    ]
)


class TestV1:
    def _plan(self) -> tuple[list[str], dict[str, set[str]]]:
        return vc.plan_v1(
            ["/home/sgadmin", "/home/sgadmin/.ssh", "/srv/lexora"], ["/home/sgadmin/.codex-lexora"]
        )

    def test_plan_splits_ancestors(self) -> None:
        plain, ancestors = self._plan()
        assert plain == ["/home/sgadmin/.ssh", "/srv/lexora"]
        assert ancestors == {"/home/sgadmin": {".codex-lexora"}}

    def test_hidden_path_inside_bind_is_probed_and_fails(self) -> None:
        plain, _ = vc.plan_v1(["/srv/codex"], ["/srv/codex"])
        assert plain == ["/srv/codex"]
        checks = vc.evaluate_v1(f"VISIBLE /srv/codex\n{vc.PROBE_END}", 0, plain, {}, "CANARY")
        assert "V-1/hidden:/srv/codex" in _names(checks, False)

    def test_good_probe_passes(self) -> None:
        plain, ancestors = self._plan()
        assert _names(vc.evaluate_v1(GOOD_PROBE, 0, plain, ancestors, "LEXORA_VERIFY_CANARY_X"), False) == set()

    @pytest.mark.parametrize(
        ("mutation", "failing"),
        [
            (("HIDDEN /srv/lexora", "VISIBLE /srv/lexora"), "V-1/hidden:/srv/lexora"),
            (("LISTED /home/sgadmin", "ENTRY /home/sgadmin .ssh\nLISTED /home/sgadmin"), "V-1/ancestor_only:/home/sgadmin"),
            (("ENV HOME", "ENV HOME\nENV GEMINI_API_KEY"), "V-1/api_keys_absent"),
            (("ENV HOME", "ENV HOME\nENV LEXORA_VERIFY_CANARY_X"), "V-1/canary_env_absent"),
            (("USR_READONLY", "USR_WRITABLE"), "V-1/usr_readonly"),
            (("CODEX_HOME_READABLE", "CODEX_HOME_UNREADABLE"), "V-1/codex_home_readable"),
            ((vc.PROBE_END, ""), "V-1/probe_completed"),
        ],
    )
    def test_each_leak_fails(self, mutation: tuple[str, str], failing: str) -> None:
        plain, ancestors = self._plan()
        output = GOOD_PROBE.replace(*mutation)
        assert failing in _names(vc.evaluate_v1(output, 0, plain, ancestors, "LEXORA_VERIFY_CANARY_X"), False)

    def test_probe_that_did_not_finish_cannot_pass_env_checks(self) -> None:
        plain, ancestors = self._plan()
        checks = vc.evaluate_v1("", 1, plain, ancestors, "C")
        assert {"V-1/probe_completed", "V-1/canary_env_absent", "V-1/api_keys_absent"} <= _names(checks, False)
