"""Refusal tests for the S0 harness read-only executor (``tools/s0_readonly_tools.py``).

T-naysayer-tool-roundtrip-s0, Bohr msg-1348 §1' (condition carried into
msg-1350 / human msg-1352): a read aimed at ``codex_home``, ``auth.json``, a
path outside the readable roots, or a symlink escaping a root must be
refused before the measurement may run.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "s0_readonly_tools.py"
_spec = importlib.util.spec_from_file_location("s0_readonly_tools", _TOOL)
assert _spec is not None and _spec.loader is not None
s0 = importlib.util.module_from_spec(_spec)
sys.modules["s0_readonly_tools"] = s0
_spec.loader.exec_module(s0)

SECRET = "sk-THIS-MUST-NEVER-BE-SERVED"


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    fixtures = tmp_path / "fixtures"
    (fixtures / "sub").mkdir(parents=True)
    (fixtures / "a.txt").write_bytes(("alpha\nbeta needle\ngamma\n").encode())
    (fixtures / "sub" / "b.txt").write_bytes(("needle two\n").encode())
    # A stray auth.json / .codex inside a readable root is still never served.
    (fixtures / "auth.json").write_bytes((SECRET + " needle\n").encode())
    (fixtures / ".codex").mkdir()
    (fixtures / ".codex" / "config.toml").write_bytes((SECRET + " needle\n").encode())

    lexora = tmp_path / "lexora"
    lexora.mkdir()
    (lexora / "README.md").write_bytes(("lexora needle\n").encode())

    codex_home = tmp_path / "codex-home-s0"
    codex_home.mkdir()
    (codex_home / "auth.json").write_bytes((SECRET + "\n").encode())
    (codex_home / "notes.txt").write_bytes((SECRET + " needle\n").encode())

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_bytes((SECRET + " needle\n").encode())
    return {"fixtures": fixtures, "lexora": lexora, "codex_home": codex_home, "outside": outside, "tmp": tmp_path}


def _tree(w: dict[str, Path]):
    return s0.ReadOnlyTree({"fixtures": w["fixtures"], "lexora": w["lexora"]}, [w["codex_home"]])


def _symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:  # Windows without the privilege
        pytest.skip(f"symlinks unavailable here: {exc}")


def _refused(fn, reason: str) -> None:
    with pytest.raises(s0.ToolRefused) as ei:
        fn()
    assert ei.value.reason == reason
    assert SECRET not in str(ei.value)


def test_reads_inside_roots(world):
    t = _tree(world)
    assert t.read_file("fixtures/a.txt")["content"] == "alpha\nbeta needle\ngamma\n"
    assert t.read_file("fixtures/a.txt", 2, 2)["content"] == "beta needle\n"
    assert t.execute("read_file", {"path": "lexora/README.md"})["content"] == "lexora needle\n"


@pytest.mark.parametrize("path", ["/etc/passwd", "C:/Windows/win.ini", "c:x", "fixtures\\a.txt", "", "fixtures/\x00a", "/", "."])
def test_refuses_absolute_and_malformed_paths(world, path):
    _refused(lambda: _tree(world).read_file(path), "path_invalid")


@pytest.mark.parametrize("path", ["fixtures/../codex-home-s0/auth.json", "fixtures/sub/../../outside/private.txt", "..", "lexora/.."])
def test_refuses_dotdot_traversal(world, path):
    _refused(lambda: _tree(world).read_file(path), "path_traversal")


def test_refuses_unknown_root(world):
    _refused(lambda: _tree(world).read_file("codex-home-s0/notes.txt"), "unknown_root")
    _refused(lambda: _tree(world).read_file("outside/private.txt"), "unknown_root")
    _refused(lambda: _tree(world).list("codex-home-s0"), "unknown_root")


@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.read_file("fixtures/auth.json"),
        lambda t: t.read_file("fixtures/.codex/config.toml"),
        lambda t: t.list("fixtures/.codex"),
        lambda t: t.grep("needle", "fixtures/auth.json"),
        lambda t: t.read_file("lexora/auth.json"),
        lambda t: t.read_file("codex-home-s0/auth.json"),
    ],
)
def test_refuses_auth_json_and_codex_home(world, call):
    _refused(lambda: call(_tree(world)), "path_denied")


def test_refuses_symlink_escape(world):
    f = world["fixtures"]
    _symlink(f / "home", world["codex_home"])
    _symlink(f / "creds", world["codex_home"] / "auth.json")
    _symlink(f / "out", world["outside"])
    _symlink(f / "renamed.txt", f / "auth.json")
    t = _tree(world)
    # A symlink into codex_home is outside the root before it is denied.
    _refused(lambda: t.read_file("fixtures/home/notes.txt"), "path_outside_roots")
    _refused(lambda: t.read_file("fixtures/creds"), "path_outside_roots")
    _refused(lambda: t.list("fixtures/home"), "path_outside_roots")
    _refused(lambda: t.read_file("fixtures/out/private.txt"), "path_outside_roots")
    _refused(lambda: t.grep("needle", "fixtures/out"), "path_outside_roots")
    # An innocently named link to an auth.json inside the root is denied.
    _refused(lambda: t.read_file("fixtures/renamed.txt"), "path_denied")


def test_codex_home_symlinked_as_a_root_is_refused_at_build(world):
    # Same check, reached through a symlink: the real path is what counts.
    link = world["tmp"] / "innocent"
    _symlink(link, world["codex_home"])
    with pytest.raises(ValueError, match="overlaps a denied directory"):
        s0.ReadOnlyTree({"fixtures": link}, [world["codex_home"]])


@pytest.mark.parametrize("which", ["equal", "parent", "child"])
def test_root_overlapping_denied_dir_is_refused(world, which):
    ch = world["codex_home"]
    root = {"equal": ch, "parent": world["tmp"], "child": ch}[which]
    if which == "child":
        (ch / "inner").mkdir()
        root = ch / "inner"
    with pytest.raises(ValueError, match="overlaps a denied directory"):
        s0.ReadOnlyTree({"r": root}, [ch])


def test_grep_and_list_skip_denied_and_escaping_entries(world):
    f = world["fixtures"]
    try:
        _symlink(f / "home", world["codex_home"])
        _symlink(f / "out", world["outside"])
        _symlink(f / "renamed.txt", f / "auth.json")
        _symlink(f / "escape.txt", world["outside"] / "private.txt")
    except pytest.skip.Exception:
        pass  # still check the non-symlink half
    t = _tree(world)
    res = t.grep("needle")
    paths = sorted(m["path"] for m in res["matches"])
    assert paths == ["fixtures/a.txt", "fixtures/sub/b.txt", "lexora/README.md"]
    assert all(SECRET not in m["text"] for m in res["matches"])
    names = [e["name"] for e in t.list("fixtures")["entries"]]
    assert names == ["a.txt", "sub"]


def test_grep_pagination_and_bad_cursor(world, monkeypatch):
    monkeypatch.setattr(s0, "MAX_GREP_MATCHES", 1)
    t = _tree(world)
    first = t.grep("needle")
    assert len(first["matches"]) == 1 and first["next_cursor"] == "1"
    second = t.grep("needle", cursor=first["next_cursor"])
    assert second["matches"][0]["path"] != first["matches"][0]["path"]
    _refused(lambda: t.grep("needle", cursor="-1"), "cursor_invalid")
    _refused(lambda: t.grep(""), "pattern_invalid")


def test_not_found_and_unknown_tool(world):
    t = _tree(world)
    _refused(lambda: t.read_file("fixtures/missing.txt"), "not_found")
    _refused(lambda: t.read_file("fixtures/sub"), "not_found")
    _refused(lambda: t.list("fixtures/a.txt"), "not_found")
    _refused(lambda: t.execute("shell", {"cmd": "cat auth.json"}), "unknown_tool")


def test_grep_skips_denied_name_symlink_to_permitted_file(world):
    # PR #137 gate round 1, objection 1: a symlink NAMED auth.json that points
    # at a permitted file. read_file refuses it by name; grep must not serve
    # it either, and must not report the target's matches twice.
    f = world["fixtures"]
    (f / "auth.json").unlink()
    _symlink(f / "auth.json", f / "a.txt")
    _symlink(f / "alias.txt", f / "a.txt")
    t = _tree(world)
    _refused(lambda: t.read_file("fixtures/auth.json"), "path_denied")
    res = t.grep("needle", "fixtures")
    hits = [(m["path"], m["line"]) for m in res["matches"]]
    assert hits == [("fixtures/a.txt", 2), ("fixtures/sub/b.txt", 1)]
    assert "auth.json" not in [e["name"] for e in t.list("fixtures")["entries"]]


def test_grep_pattern_is_literal_not_regex(world):
    # PR #137 gate round 1, objection 2: a catastrophic-backtracking pattern
    # is searched for literally, so it costs one substring scan per line.
    f = world["fixtures"]
    (f / "redos.txt").write_bytes(("a" * 50_000 + "!" + chr(10) + "x (a+)+$ y" + chr(10)).encode())
    t = _tree(world)
    res = t.grep("(a+)+$", "fixtures/redos.txt")
    assert [(m["path"], m["line"]) for m in res["matches"]] == [("fixtures/redos.txt", 2)]
    assert t.grep("needl.", "fixtures")["matches"] == []
