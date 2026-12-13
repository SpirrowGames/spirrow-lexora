"""``tools/s0_teardown.py`` -- S0 teardown steps 1-5 (procedure §3.0 (a)).

Runs against a temporary tree with a fake command runner, a fake ``/proc``
and a fake port probe, so it needs neither root nor systemd.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "s0_teardown.py"
_spec = importlib.util.spec_from_file_location("s0_teardown", _TOOL)
assert _spec is not None and _spec.loader is not None
td = importlib.util.module_from_spec(_spec)
sys.modules["s0_teardown"] = td
_spec.loader.exec_module(td)

UNITS = Path(__file__).resolve().parent.parent / "deploy" / "s0"


class Host:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.s0_home = root / "srv" / "codex-home-s0"
        self.s0_home.mkdir(parents=True)
        (self.s0_home / "auth.json").write_text("{}", encoding="utf-8")
        self.s0_work = root / "s0"
        (self.s0_work / "config").mkdir(parents=True)
        (self.s0_work / "config" / "lexora_config.yaml").write_text(
            "routing:\n  backends:\n    s0-codex:\n      codex:\n        tool_relay: true\n", encoding="utf-8"
        )
        self.prod_config = root / "prod" / "lexora_config.yaml"
        self.prod_config.parent.mkdir()
        self.prod_config.write_text(
            "routing:\n  tiers:\n    naysayer:\n      backend: naysayer-codex\n", encoding="utf-8"
        )
        self.env_file = root / "prod" / "environment"
        self.env_file.write_text("LEXORA_CODEX_RO_BINDS=/etc/resolv.conf\n", encoding="utf-8")
        self.proc = root / "proc"
        self.proc.mkdir()
        self.commands: list[list[str]] = []
        self.listening = False
        #: Exit status the fake ``verify_production`` returns.
        self.verify_status = 0

    def runner(self, argv: Sequence[str]) -> int:
        self.commands.append(list(argv))
        if "lexora.s0.verify_production" in argv:
            return self.verify_status
        if argv[:2] == ["systemctl", "stop"]:
            for pid in list(self.proc.iterdir()):
                for f in pid.iterdir():
                    f.unlink()
                pid.rmdir()
            self.listening = False
        return 0

    def spawn(self, pid: str, env: dict[str, str]) -> None:
        d = self.proc / pid
        d.mkdir()
        (d / "environ").write_bytes(b"\0".join(f"{k}={v}".encode() for k, v in env.items()) + b"\0")

    def teardown(self, **overrides: object) -> object:
        kwargs: dict[str, object] = dict(
            s0_home=self.s0_home,
            s0_work=self.s0_work,
            service_user="lexora",
            prod_config=self.prod_config,
            prod_python="/srv/lexora/.venv/bin/python",
            prod_env_files=[self.env_file],
            proc_root=self.proc,
            runner=self.runner,
            port_probe=lambda host, port: self.listening,
        )
        kwargs.update(overrides)
        return td.Teardown(**kwargs)


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(tmp_path)


def test_full_teardown(host: Host, capsys: pytest.CaptureFixture[str]) -> None:
    host.spawn("100", {"CODEX_HOME": str(host.s0_home), "PATH": "/usr/bin"})
    host.listening = True
    assert host.teardown().run() == 0
    out = capsys.readouterr().out
    for n in range(1, 6):
        assert f"step {n}: ok" in out
    assert not host.s0_home.exists()
    assert not (host.s0_work / "config" / "lexora_config.yaml").exists()
    assert ["systemctl", "stop", "lexora-s0"] in host.commands
    logout = [c for c in host.commands if c[-1] == "logout"]
    assert logout and f"CODEX_HOME={host.s0_home}" in logout[0]
    # Production is untouched.
    assert host.prod_config.exists() and host.env_file.exists()


def test_second_run_only_rechecks(host: Host, capsys: pytest.CaptureFixture[str]) -> None:
    assert host.teardown().run() == 0
    host.commands.clear()
    assert host.teardown().run() == 0
    assert not [c for c in host.commands if c[-1] == "logout"]  # nothing left to log out
    assert "all ok" in capsys.readouterr().out


def test_leftover_process_fails_step1_but_credential_still_goes(host: Host) -> None:
    def runner_that_does_not_stop(argv: Sequence[str]) -> int:
        host.commands.append(list(argv))
        return 0

    host.spawn("200", {"CODEX_HOME": str(host.s0_home)})
    assert host.teardown(runner=runner_that_does_not_stop).run() == 1
    assert not host.s0_home.exists()


def test_production_codex_home_process_is_not_ours(host: Host) -> None:
    host.spawn("300", {"CODEX_HOME": "/srv/lexora/codex-home"})
    assert host.teardown(runner=lambda argv: 0).run() == 0


def test_listener_left_fails(host: Host) -> None:
    assert host.teardown(port_probe=lambda h, p: True).run() == 1


def test_failed_logout_does_not_stop_deletion(host: Host) -> None:
    def runner(argv: Sequence[str]) -> int:
        return 1 if argv[-1] == "logout" else 0

    assert host.teardown(runner=runner).run() == 0
    assert not host.s0_home.exists()


def test_refuses_to_delete_a_home_without_the_marker(host: Host, tmp_path: Path) -> None:
    production_home = tmp_path / "codex-home"
    production_home.mkdir()
    (production_home / "auth.json").write_text("{}", encoding="utf-8")
    assert host.teardown(s0_home=production_home).run() == 1
    assert (production_home / "auth.json").exists()


@pytest.mark.parametrize(
    "line", ["    s0-measure:\n", "        codex_home: /srv/lexora/codex-home-s0\n", "s0_guard:\n"]
)
def test_production_config_with_measurement_traces_fails(host: Host, line: str) -> None:
    host.prod_config.write_text(host.prod_config.read_text(encoding="utf-8") + line, encoding="utf-8")
    assert host.teardown().run() == 1


def test_production_env_with_measurement_traces_fails(host: Host) -> None:
    host.env_file.write_text("CODEX_HOME=/srv/lexora/codex-home-s0\n", encoding="utf-8")
    assert host.teardown().run() == 1


def test_unreadable_production_config_fails(host: Host) -> None:
    host.prod_config.unlink()
    assert host.teardown().run() == 1


def test_effective_config_trace_fails(host: Host, capsys: pytest.CaptureFixture[str]) -> None:
    """PR #140 gate round 1 objection 5: the relay check is the application
    loader's (``lexora.s0.verify_production``), and a non-zero exit -- a
    trace, or "could not verify" -- fails the step, while the credential
    still goes."""
    for status in (1, 2):
        host.verify_status = status
        assert host.teardown().run() == 1
        assert "step 4: FAILED" in capsys.readouterr().out
    assert not host.s0_home.exists()


def test_verify_runs_the_production_loader_with_env_files_by_path(host: Host) -> None:
    host.env_file.write_text("SECRET_API_KEY=do-not-put-me-in-argv\n", encoding="utf-8")
    host.teardown().run()
    verify = [c for c in host.commands if "lexora.s0.verify_production" in c]
    assert verify, host.commands
    argv = verify[0]
    assert argv[:4] == ["/srv/lexora/.venv/bin/python", "-I", "-m", "lexora.s0.verify_production"]
    assert ["--config", str(host.prod_config)] == argv[4:6]
    assert ["--env-file", str(host.env_file)] == argv[6:8]
    assert ["--tier", "s0-measure"] == argv[8:10]
    assert not any("do-not-put-me-in-argv" in a for c in host.commands for a in c)


@pytest.mark.parametrize("which", ["config_dir", "env_missing", "env_dir", "env_not_utf8"])
def test_unreadable_required_file_fails_but_teardown_continues(
    host: Host, which: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR #140 gate round 1 objection 4: an existing production config that
    cannot be read, or a configured environment file that is missing or
    unreadable, fails step 5 instead of being skipped; steps 1-4 still run."""
    if which == "config_dir":
        host.prod_config.unlink()
        host.prod_config.mkdir()  # exists, cannot be read as a file
    elif which == "env_missing":
        host.env_file.unlink()
    elif which == "env_dir":
        host.env_file.unlink()
        host.env_file.mkdir()
    else:
        host.env_file.write_bytes(b"\xff\xfe\x00bad")
    assert host.teardown().run() == 1
    out = capsys.readouterr().out
    assert "step 5: FAILED" in out
    assert "all ok" not in out
    assert not host.s0_home.exists()
    assert not (host.s0_work / "config" / "lexora_config.yaml").exists()


def test_from_env_requires_settings() -> None:
    with pytest.raises(SystemExit):
        td.Teardown.from_env({"S0_HOME": "/srv/lexora/codex-home-s0"})
    with pytest.raises(SystemExit):
        td.Teardown.from_env(
            {"S0_HOME": "/", "S0_WORK": "/srv/s0", "S0_SERVICE_USER": "lexora", "PROD_CONFIG": "/x", "PROD_PYTHON": "/p"}
        )
    with pytest.raises(SystemExit):  # PROD_PYTHON is required (steps 4-5 need the loader)
        td.Teardown.from_env(
            {"S0_HOME": "/srv/codex-home-s0", "S0_WORK": "/srv/s0", "S0_SERVICE_USER": "lexora", "PROD_CONFIG": "/x"}
        )
    ok = td.Teardown.from_env(
        {"S0_HOME": "/srv/codex-home-s0", "S0_WORK": "/srv/s0", "S0_SERVICE_USER": "lexora", "PROD_CONFIG": "/x", "PROD_PYTHON": "/p"}
    )
    assert ok.prod_python == "/p"


def test_units_run_the_teardown_on_boot_and_from_the_timer() -> None:
    service = (UNITS / "lexora-s0-teardown.service").read_text(encoding="utf-8")
    timer = (UNITS / "lexora-s0-teardown.timer").read_text(encoding="utf-8")
    assert "Type=oneshot" in service
    assert "WantedBy=multi-user.target" in service
    assert "/usr/local/libexec/lexora-s0-teardown" in service
    for key in ("S0_HOME", "S0_WORK", "S0_SERVICE_USER", "PROD_CONFIG", "PROD_PYTHON"):
        assert f"Environment={key}=" in service
    assert "Persistent=true" in timer
    assert "Unit=lexora-s0-teardown.service" in timer
    assert "WantedBy=timers.target" in timer
