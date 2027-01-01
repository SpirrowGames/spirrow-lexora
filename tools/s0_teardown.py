#!/usr/bin/env python3
"""S0 measurement teardown, steps 1-5 (T-naysayer-tool-roundtrip-s0).

``docs/design/s0-measurement-procedure.md`` §3 / §3.0 (a). Installed on the
production host as ``/usr/local/libexec/lexora-s0-teardown`` and run, as
root, by ``deploy/s0/lexora-s0-teardown.service`` (on every boot and from
the timer at T0 + 44 h) or by hand. Standard library only: it must run
without Lexora's virtualenv.

Every step runs, in order, even after an earlier one failed: the credential
(step 3) must go even if a process could not be confirmed stopped. Each
step prints ``step N: ok|FAILED: ...``; the exit status is 0 only when all
five checks passed. Running it again after a complete teardown only
re-checks, so it is safe to run any number of times.

Settings come from the environment (the unit sets them):

  S0_HOME            measurement codex_home (required, absolute)
  S0_WORK            measurement process WorkingDirectory (required, absolute)
  S0_SERVICE_USER    user that owns S0_HOME (required)
  S0_PORT            measurement port on 127.0.0.1 (default 8119)
  S0_UNIT            measurement unit name (default lexora-s0)
  S0_TIER            measurement tier name (default s0-measure)
  PROD_CONFIG        production lexora_config.yaml (needed by steps 4-5,
                     absolute)
  PROD_ENV_FILES     ':'-separated production environment files (optional,
                     each absolute)
  PROD_PYTHON        the production virtualenv's python (needed by step 4,
                     absolute):
                     it runs ``lexora.s0.verify_production`` with it, so the
                     effective settings are checked by the application's
                     own loader (PR #140 gate round 1 objection 5)
  PROD_WORK          the production unit's WorkingDirectory (needed by step
                     4, absolute): ``verify_production`` runs there, because
                     the loader judges ``ro_binds`` against its cwd
  CODEX_BIN          codex executable (default codex)

Only the S0_* settings, which decide what is deleted, are required at start
(S0_HOME and S0_WORK must also be absolute and not /). The PROD_* settings
are used only by the checks in steps 4-5: one that is missing or malformed
fails the check that needs it, while steps 1-3 and the removal of the
measurement config in step 4 still run, so a check setting can never keep
the credential on the host (T-naysayer-tool-roundtrip-s0 msg-1518/1519).
Pinned by ``tests/test_s0_teardown.py::test_bad_prod_setting_fails_checks_but_credential_and_config_go``.

Pinned by ``tests/test_s0_teardown.py``.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class Runner(Protocol):
    """Runs a command (optionally in a working directory), returns its exit
    status. Never raises for a non-zero exit."""

    def __call__(self, argv: Sequence[str], cwd: Path | None = None) -> int: ...


#: True when something accepts a TCP connection on (host, port).
PortProbe = Callable[[str, int], bool]

#: The measurement codex_home's name in every measurement artefact.
S0_HOME_MARKER = "codex-home-s0"


def run_command(argv: Sequence[str], cwd: Path | None = None) -> int:
    try:
        return subprocess.run(list(argv), check=False, timeout=120, cwd=cwd).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  command {argv[0]!r} could not run: {exc}")
        return 127


def port_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


#: The measurement port, used by both the dataclass and ``from_env`` when
#: ``S0_PORT`` is unset. Pinned to config/s0_measurement.yaml by
#: tests/test_s0_measurement_config.py::test_measurement_port_is_the_one_teardown_and_its_unit_check.
DEFAULT_PORT = 8119


@dataclass
class Teardown:
    s0_home: Path
    s0_work: Path
    service_user: str
    prod_config: Path | None
    prod_python: str | None
    prod_work: Path | None = None
    prod_env_files: list[Path] = field(default_factory=list)
    port: int = DEFAULT_PORT
    unit: str = "lexora-s0"
    tier: str = "s0-measure"
    codex_bin: str = "codex"
    proc_root: Path = Path("/proc")
    runner: Runner = run_command
    port_probe: PortProbe = port_listening

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Teardown":
        missing = [k for k in ("S0_HOME", "S0_WORK", "S0_SERVICE_USER") if not env.get(k)]
        if missing:
            raise SystemExit(f"lexora-s0-teardown: missing settings {missing}")
        for key in ("S0_HOME", "S0_WORK"):
            if not os.path.isabs(env[key]) or env[key].rstrip("/") in ("", "/"):
                raise SystemExit(f"lexora-s0-teardown: {key} must be an absolute path other than /")
        return cls(
            s0_home=Path(env["S0_HOME"]),
            s0_work=Path(env["S0_WORK"]),
            service_user=env["S0_SERVICE_USER"],
            prod_config=Path(env["PROD_CONFIG"]) if env.get("PROD_CONFIG") else None,
            prod_python=env.get("PROD_PYTHON") or None,
            prod_work=Path(env["PROD_WORK"]) if env.get("PROD_WORK") else None,
            prod_env_files=[Path(p) for p in env.get("PROD_ENV_FILES", "").split(":") if p],
            port=int(env.get("S0_PORT", str(DEFAULT_PORT))),
            unit=env.get("S0_UNIT", "lexora-s0"),
            tier=env.get("S0_TIER", "s0-measure"),
            codex_bin=env.get("CODEX_BIN", "codex"),
        )

    # ---- step 1: stop the measurement process and its children ------------

    def processes_with_home(self) -> list[str]:
        """PIDs whose environment carries CODEX_HOME=<s0_home>."""
        needle = f"CODEX_HOME={self.s0_home}".encode()
        found: list[str] = []
        if not self.proc_root.is_dir():
            return found
        for entry in self.proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                environ = (entry / "environ").read_bytes()
            except OSError:
                continue
            if needle in environ.split(b"\0"):
                found.append(entry.name)
        return found

    def step1(self) -> str | None:
        # A unit that is not loaded makes ``systemctl stop`` fail: that is
        # "already stopped", so the result is judged by the checks below.
        self.runner(["systemctl", "stop", self.unit])
        left = self.processes_with_home()
        if left:
            return f"processes with CODEX_HOME={self.s0_home} still running: {left}"
        if self.port_probe("127.0.0.1", self.port):
            return f"something still listens on 127.0.0.1:{self.port}"
        return None

    # ---- step 2: codex logout --------------------------------------------

    def step2(self) -> str | None:
        if not self.s0_home.exists():
            return None  # nothing logged in here any more
        status = self.runner(
            ["runuser", "-u", self.service_user, "--", "env", f"CODEX_HOME={self.s0_home}", self.codex_bin, "logout"]
        )
        # A failed logout does not stop the teardown: step 3 deletes the
        # token itself. It is reported so step 7 (server-side revocation)
        # is not skipped on the strength of it.
        if status != 0:
            print(f"  note: codex logout exited {status}; the token file is removed in step 3")
        return None

    # ---- step 3: delete the measurement codex_home ------------------------

    def step3(self) -> str | None:
        if S0_HOME_MARKER not in self.s0_home.name:
            return f"refusing to delete {self.s0_home}: its name does not contain {S0_HOME_MARKER!r}"
        if self.s0_home.is_symlink():
            self.s0_home.unlink()
        elif self.s0_home.exists():
            shutil.rmtree(self.s0_home, ignore_errors=True)
        if os.path.lexists(self.s0_home):
            return f"{self.s0_home} still exists"
        return None

    # ---- step 4: flag off: remove the measurement config -------------------

    def relative_prod_files(self) -> list[str]:
        """Problems with PROD_CONFIG / PROD_ENV_FILES as file paths.

        Both must be absolute: step 4 hands them to ``verify_production``
        running in PROD_WORK while step 5 reads them in this process's cwd,
        so a relative path would make the two checks read different files.
        A relative path fails both checks (and never stops the removal).
        Pinned by
        ``tests/test_s0_teardown.py::test_bad_prod_setting_fails_checks_but_credential_and_config_go``.
        """
        problems = []
        if self.prod_config is None:
            problems.append("PROD_CONFIG is not set")
        elif not os.path.isabs(self.prod_config):
            problems.append(f"PROD_CONFIG {self.prod_config} is not an absolute path")
        for path in self.prod_env_files:
            if not os.path.isabs(path):
                problems.append(f"PROD_ENV_FILES entry {path} is not an absolute path")
        return problems

    def verify_production(self) -> str | None:
        """Production's effective settings, through the application loader.

        ``tool_relay`` / ``progress_silence_s`` off, no S0 tier, no
        ``s0_guard``, no measurement codex_home -- however the YAML or an
        environment file spells them. Any exit other than 0 (a trace, or
        the check could not be made) fails the step. Pinned by
        ``tests/test_s0_teardown.py::test_effective_config_trace_fails`` and
        ``tests/test_s0_verify_production.py``.

        It runs in ``prod_work`` (the production WorkingDirectory) with
        ``-B``, so the loader judges what production's own loader judges
        and no root-owned ``.pyc`` is left in the production tree. Pinned by
        ``tests/test_s0_teardown.py::test_verify_runs_in_prod_work_with_B_and_nothing_else_does``.
        """
        problems = []
        if not self.prod_python:
            problems.append("PROD_PYTHON is not set")
        elif not os.path.isabs(self.prod_python):
            # A relative interpreter would be resolved against PROD_WORK
            # (the child's cwd), i.e. picked from the production checkout.
            problems.append(f"PROD_PYTHON {self.prod_python} is not an absolute path")
        problems += self.relative_prod_files()
        if self.prod_work is None:
            problems.append("PROD_WORK is not set")
        elif not os.path.isabs(self.prod_work) or not self.prod_work.is_dir():
            problems.append(f"PROD_WORK {self.prod_work} is not an absolute path to a directory")
        if problems:
            return "production effective settings not checked: " + "; ".join(problems)
        assert self.prod_python is not None and self.prod_config is not None and self.prod_work is not None
        argv = [self.prod_python, "-B", "-I", "-m", "lexora.s0.verify_production", "--config", str(self.prod_config)]
        for path in self.prod_env_files:
            argv += ["--env-file", str(path)]
        argv += ["--tier", self.tier]
        status = self.runner(argv, cwd=self.prod_work)
        if status != 0:
            return f"production effective settings not verified clean (verify_production exited {status})"
        return None

    def step4(self) -> str | None:
        config = self.s0_work / "config" / "lexora_config.yaml"
        if config.exists():
            try:
                config.unlink()
            except OSError as exc:
                return f"could not remove {config}: {exc}"
        if config.exists():
            return f"{config} still exists"
        return self.verify_production()

    # ---- step 5: production has no measurement tier ------------------------

    def step5(self) -> str | None:
        """Text search for measurement names, as a second net under step 4.

        Every file must be read: a production config or a configured
        environment file that cannot be read fails the step (PR #140 gate
        round 1 objection 4). Pinned by
        ``tests/test_s0_teardown.py::test_unreadable_required_file_fails_but_teardown_continues``.
        """
        problems = self.relative_prod_files()
        if problems:
            return "; ".join(problems)
        assert self.prod_config is not None
        unreadable: list[str] = []
        for path in (self.prod_config, *self.prod_env_files):
            text = _read(path)
            if text is None:
                unreadable.append(str(path))
                continue
            for needle in (self.tier, S0_HOME_MARKER, "s0_guard", "progress_silence_s"):
                if needle in text:
                    return f"{path} mentions {needle!r}"
        if unreadable:
            return f"could not read {unreadable}"
        return None

    def run(self) -> int:
        failed = 0
        for number, step in enumerate((self.step1, self.step2, self.step3, self.step4, self.step5), start=1):
            try:
                problem = step()
            except Exception as exc:  # noqa: BLE001 - report and go on to the next step
                problem = f"{type(exc).__name__}: {exc}"
            if problem is None:
                print(f"step {number}: ok")
            else:
                failed += 1
                print(f"step {number}: FAILED: {problem}")
        print("teardown steps 1-5: " + ("all ok" if not failed else f"{failed} FAILED"))
        return 0 if not failed else 1


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def main() -> int:
    return Teardown.from_env(os.environ).run()


if __name__ == "__main__":
    sys.exit(main())
