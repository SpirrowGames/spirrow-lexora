"""SU-4: grammars and grammar_versions (tree-sitter grammar versions pinned)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from lexora.syntax import grammars

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

SAMPLES = {
    "python": b"def f():\n    return 1\n",
    "javascript": b"function f() {\n  return 1;\n}\n",
    "typescript": b"function f(x: number): number {\n  return x;\n}\n",
    "tsx": b"const a = <div>{x}</div>;\n",
    "ruby": b"class Example\n  def f\n    1\n  end\nend\n",
    "markdown": b"# Title\n\nA paragraph.\n\n- a\n- b\n",
}


def _pins() -> dict[str, str]:
    deps = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    pins: dict[str, str] = {}
    for dep in deps:
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", dep.strip())
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


@pytest.mark.parametrize("lang", grammars.LANGUAGES)
def test_every_language_parses_a_sample_without_error(lang: str) -> None:
    tree = grammars.new_parser(lang).parse(SAMPLES[lang])
    assert not tree.root_node.has_error


def test_samples_cover_every_language() -> None:
    assert set(SAMPLES) == set(grammars.LANGUAGES)


def test_grammar_versions_match_pyproject_pins() -> None:
    pins = _pins()
    versions = grammars.grammar_versions()
    assert set(versions) == set(grammars.LANGUAGES)
    for lang, dist in grammars.grammar_distributions().items():
        assert dist in pins, f"{dist} is not pinned with == in pyproject.toml"
        assert versions[lang] == pins[dist]


def test_tree_sitter_core_is_pinned() -> None:
    assert "tree-sitter" in _pins()


@pytest.mark.parametrize(
    ("path", "lang"),
    [
        ("src/a.py", "python"),
        ("A.PY", "python"),
        ("web/x.mjs", "javascript"),
        ("ui/x.ts", "typescript"),
        ("ui/x.tsx", "tsx"),
        ("lib/x.rb", "ruby"),
        ("docs/README.md", "markdown"),
        ("win\\style\\x.py", "python"),
    ],
)
def test_language_for_path(path: str, lang: str) -> None:
    assert grammars.language_for_path(path) == lang


@pytest.mark.parametrize("path", ["Makefile", "a.ps1", "a.yaml", "a.py.txt", ".py/README"])
def test_no_grammar_for_other_paths(path: str) -> None:
    assert grammars.language_for_path(path) is None


def test_every_extension_maps_to_a_known_language() -> None:
    assert set(grammars.EXTENSIONS.values()) <= set(grammars.LANGUAGES)


def test_grammar_versions_returns_a_fresh_dict_per_call() -> None:
    # PR #151 gate round 1, Obj-6: mutating one caller's result does not change the next
    first = grammars.grammar_versions()
    first.clear()
    assert grammars.grammar_versions() != {}
