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
  S0_PORT            measurement port on 127.0.0.1 (default 8111)
  S0_UNIT            measurement unit name (default lexora-s0)
  S0_TIER            measurement tier name (default s0-measure)
  PROD_CONFIG        production lexora_config.yaml (required)
  PROD_ENV_FILES     ':'-separated production environment files (optional)
  CODEX_BIN          codex executable (default codex)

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

#: Runs a command, returns its exit status. Never raises for a non-zero exit.
Runner = Callable[[Sequence[str]], int]

#: True when something accepts a TCP connection on (host, port).
PortProbe = Callable[[str, int], bool]

#: The measurement codex_home's name in every measurement artefact.
S0_HOME_MARKER = "codex-home-s0"


def run_command(argv: Sequence[str]) -> int:
    try:
        return subprocess.run(list(argv), check=False, timeout=120).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  command {argv[0]!r} could not run: {exc}")
        return 127


def port_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


@dataclass
class Teardown:
    s0_home: Path
    s0_work: Path
    service_user: str
    prod_config: Path
    prod_env_files: list[Path] = field(default_factory=list)
    port: int = 8111
    unit: str = "lexora-s0"
    tier: str = "s0-measure"
    codex_bin: str = "codex"
    proc_root: Path = Path("/proc")
    runner: Runner = run_command
    port_probe: PortProbe = port_listening

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Teardown":
        missing = [k for k in ("S0_HOME", "S0_WORK", "S0_SERVICE_USER", "PROD_CONFIG") if not env.get(k)]
        if missing:
            raise SystemExit(f"lexora-s0-teardown: missing settings {missing}")
        for key in ("S0_HOME", "S0_WORK"):
            if not os.path.isabs(env[key]) or env[key].rstrip("/") in ("", "/"):
                raise SystemExit(f"lexora-s0-teardown: {key} must be an absolute path other than /")
        return cls(
            s0_home=Path(env["S0_HOME"]),
            s0_work=Path(env["S0_WORK"]),
            service_user=env["S0_SERVICE_USER"],
            prod_config=Path(env["PROD_CONFIG"]),
            prod_env_files=[Path(p) for p in env.get("PROD_ENV_FILES", "").split(":") if p],
            port=int(env.get("S0_PORT", "8111")),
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

    def step4(self) -> str | None:
        config = self.s0_work / "config" / "lexora_config.yaml"
        if config.exists():
            try:
                config.unlink()
            except OSError as exc:
                return f"could not remove {config}: {exc}"
        if config.exists():
            return f"{config} still exists"
        for path in (self.prod_config, *self.prod_env_files):
            text = _read(path)
            if text is not None and _relay_on(text):
                return f"{path} still turns tool_relay on"
        return None

    # ---- step 5: production has no measurement tier ------------------------

    def step5(self) -> str | None:
        if not self.prod_config.is_file():
            return f"production config {self.prod_config} is not readable"
        for path in (self.prod_config, *self.prod_env_files):
            text = _read(path)
            if text is None:
                continue
            for needle in (self.tier, S0_HOME_MARKER, "s0_guard", "progress_silence_s"):
                if needle in text:
                    return f"{path} mentions {needle!r}"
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
    except OSError:
        return None


def _relay_on(text: str) -> bool:
    """A ``tool_relay: true`` line, ignoring comments and spacing."""
    for line in text.splitlines():
        body = line.split("#", 1)[0].strip().replace(" ", "").lower()
        if body in ("tool_relay:true", "tool_relay:yes", "tool_relay:on"):
            return True
    return False


def main() -> int:
    return Teardown.from_env(os.environ).run()


if __name__ == "__main__":
    sys.exit(main())
