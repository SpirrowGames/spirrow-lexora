"""``lexora.s0.verify_production`` -- teardown's check of production's
*effective* settings (PR #140 gate round 1 objection 5).

Runs the application's real loader on the repository's configs and on
variants that spell the relay differently, so a YAML form or an
environment file the text search would miss is still caught.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from lexora.s0.verify_production import (
    EXIT_CLEAN,
    EXIT_TRACE,
    EXIT_UNVERIFIED,
    Unverifiable,
    main,
    parse_env_file,
    verify,
)

ROOT = Path(__file__).resolve().parent.parent
PROD = ROOT / "config" / "lexora_config.yaml"
S0 = ROOT / "config" / "s0_measurement.yaml"


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    text = S0.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "variant.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_production_config_is_clean() -> None:
    status, lines = verify(PROD, [], "s0-measure")
    assert status == EXIT_CLEAN, lines


def test_measurement_config_has_every_trace() -> None:
    status, lines = verify(S0, [], "s0-measure")
    assert status == EXIT_TRACE
    text = "\n".join(lines)
    for needle in ("s0_guard", "'s0-measure'", "tool_relay on", "progress_silence_s", "measurement codex_home"):
        assert needle in text


@pytest.mark.parametrize(
    "spelling",
    ["tool_relay: !!bool true", "tool_relay: True", "tool_relay: TRUE", "{tool_relay: true}"],
)
def test_relay_spellings_the_text_search_missed_are_caught(tmp_path: Path, spelling: str) -> None:
    if spelling.startswith("{"):
        # A flow mapping: rewrite the whole line as one.
        path = _variant(tmp_path, "        tool_relay: true\n", "        flow: " + spelling + "\n")
        # 'flow' is not a field; the loader refuses -> unverified, never clean.
        status, _ = verify(path, [], "s0-measure")
        assert status != EXIT_CLEAN
        return
    path = _variant(tmp_path, "tool_relay: true", spelling)
    status, lines = verify(path, [], "s0-measure")
    assert status == EXIT_TRACE
    assert any("tool_relay on" in line for line in lines)


def test_relay_alone_is_a_trace(tmp_path: Path) -> None:
    """Only the relay left on (tier, silence and home already gone)."""
    text = S0.read_text(encoding="utf-8")
    text = text.replace("progress_silence_s: 180", "# removed").replace("s0-measure", "renamed-tier")
    path = tmp_path / "relay_only.yaml"
    path.write_text(text.replace("codex-home-s0", "codex-home-x"), encoding="utf-8")
    status, lines = verify(path, [], "s0-measure")
    assert status == EXIT_TRACE
    assert any("tool_relay on" in line for line in lines)


def test_environment_file_is_applied_to_the_loader(tmp_path: Path) -> None:
    """A production environment file reaches create_settings: a value the
    loader refuses makes the verification fail rather than pass."""
    env = tmp_path / "environment"
    env.write_text("LEXORA_CODEX_RO_BINDS=/etc/a::/etc/b\n", encoding="utf-8")  # refused: empty element
    before = dict(os.environ)
    status, lines = verify(PROD, [env], "s0-measure")
    assert status == EXIT_UNVERIFIED, lines
    assert dict(os.environ) == before  # restored


def test_missing_config_is_unverified(tmp_path: Path) -> None:
    status, _ = verify(tmp_path / "absent.yaml", [], "s0-measure")
    assert status == EXIT_UNVERIFIED


def test_unreadable_config_is_unverified(tmp_path: Path) -> None:
    status, _ = verify(tmp_path, [], "s0-measure")  # a directory cannot be read
    assert status == EXIT_UNVERIFIED


def test_missing_environment_file_is_unverified(tmp_path: Path) -> None:
    status, _ = verify(PROD, [tmp_path / "absent-env"], "s0-measure")
    assert status == EXIT_UNVERIFIED


def test_unparseable_environment_line_is_unverified(tmp_path: Path) -> None:
    env = tmp_path / "environment"
    env.write_text("this is not an assignment\n", encoding="utf-8")
    status, _ = verify(PROD, [env], "s0-measure")
    assert status == EXIT_UNVERIFIED


def test_parse_env_file_forms() -> None:
    text = '# c\n; c\n\nA=1\nexport B="two words"\nC=\'x\'\n D = y \n'
    assert parse_env_file(text, "f") == {"A": "1", "B": "two words", "C": "x", "D": "y"}
    for bad in ("=x\n", "1A=x\n", "A-B=x\n", "A=x \\\n"):
        with pytest.raises(Unverifiable):
            parse_env_file(bad, "f")


def test_main_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config", str(PROD)]) == EXIT_CLEAN
    assert main(["--config", str(S0)]) == EXIT_TRACE
    assert "trace:" in capsys.readouterr().out
