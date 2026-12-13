"""Verify the production Lexora's *effective* settings carry no S0 trace.

Teardown steps 4-5 (``docs/design/s0-measurement-procedure.md`` §3) ask
that production has the tool relay off and no measurement tier. A text
search of the YAML cannot answer that: a YAML tag (``!!bool true``), a flow
mapping or an environment variable can turn a setting on without the line
the search looks for (PR #140 gate round 1 objection 5). So this module
loads the production config with the application's own loader,
:func:`lexora.config.create_settings`, under the production unit's
environment files, and checks the resulting :class:`~lexora.config.Settings`.

Run by ``tools/s0_teardown.py`` with the production virtualenv's Python::

    <prod python> -I -m lexora.s0.verify_production --config <yaml> \\
        [--env-file <file>]... [--tier s0-measure]

The environment files are read here, not passed on the command line, so
their values (API keys among them) never appear in a process's argv.

Exit status: 0 = loaded and clean; 1 = loaded, an S0 trace is present;
2 = could not verify (a file missing or unreadable, an environment line
that cannot be parsed, or the loader refused the config). Every outcome
other than 0 is a failed verification. Pinned by
``tests/test_s0_verify_production.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

#: The measurement codex_home's name in every measurement artefact
#: (same as ``tools/s0_teardown.py``'s ``S0_HOME_MARKER``).
S0_HOME_MARKER = "codex-home-s0"

EXIT_CLEAN = 0
EXIT_TRACE = 1
EXIT_UNVERIFIED = 2


class Unverifiable(Exception):
    """The verification could not be carried out."""


def parse_env_file(text: str, path: str) -> dict[str, str]:
    """Parse a systemd ``EnvironmentFile`` (the subset production uses).

    ``KEY=VALUE`` per line; blank lines and lines starting with ``#`` or
    ``;`` are skipped; an optional ``export`` prefix and one pair of
    matching surrounding quotes are removed. Anything else (a line without
    ``=``, an invalid key, a line continuation) raises :class:`Unverifiable`
    rather than being skipped, so a value this parser cannot read cannot
    hide a setting.
    """
    env: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.endswith("\\"):
            raise Unverifiable(f"{path}:{number}: line continuation is not supported")
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or not (key[0].isalpha() or key[0] == "_") or not all(
            c.isalnum() or c == "_" for c in key
        ):
            raise Unverifiable(f"{path}:{number}: not a KEY=VALUE line")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[key] = value
    return env


def s0_traces(settings: Any, tier: str) -> list[str]:
    """The S0 traces in loaded settings; empty when production is clean."""
    traces: list[str] = []
    if getattr(settings, "s0_guard", None) is not None:
        traces.append("s0_guard is set")
    routing = settings.routing
    if tier in routing.tiers:
        traces.append(f"tier {tier!r} is configured")
    for name, backend in routing.backends.items():
        codex = getattr(backend, "codex", None)
        if codex is None:
            continue
        if codex.tool_relay:
            traces.append(f"backend {name!r} has tool_relay on")
        if codex.progress_silence_s is not None:
            traces.append(f"backend {name!r} sets progress_silence_s")
        if S0_HOME_MARKER in str(codex.codex_home):
            traces.append(f"backend {name!r} uses the measurement codex_home")
    return traces


def verify(config: Path, env_files: Sequence[Path], tier: str) -> tuple[int, list[str]]:
    """Load ``config`` under ``env_files`` and check it. Returns (exit, lines)."""
    try:
        try:
            config.read_bytes()
        except OSError as exc:
            # create_settings treats a missing file as an empty config; an
            # unreadable one must not pass as "clean".
            raise Unverifiable(f"production config {config} is not readable: {exc}") from exc
        overlay: dict[str, str] = {}
        for path in env_files:
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise Unverifiable(f"environment file {path} is not readable: {exc}") from exc
            overlay.update(parse_env_file(text, str(path)))
        saved = dict(os.environ)
        os.environ.update(overlay)
        try:
            from lexora.config import create_settings

            try:
                settings = create_settings(config)
            except Exception as exc:  # noqa: BLE001 - any refusal means "not verified"
                raise Unverifiable(f"the application loader refused {config}: {type(exc).__name__}: {exc}") from exc
        finally:
            os.environ.clear()
            os.environ.update(saved)
    except Unverifiable as exc:
        return EXIT_UNVERIFIED, [f"unverified: {exc}"]
    traces = s0_traces(settings, tier)
    if traces:
        return EXIT_TRACE, [f"trace: {t}" for t in traces]
    return EXIT_CLEAN, ["clean"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lexora.s0.verify_production")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--env-file", action="append", default=[], type=Path)
    parser.add_argument("--tier", default="s0-measure")
    args = parser.parse_args(argv)
    status, lines = verify(args.config, args.env_file, args.tier)
    for line in lines:
        print(f"  verify_production: {line}")
    return status


if __name__ == "__main__":
    sys.exit(main())
