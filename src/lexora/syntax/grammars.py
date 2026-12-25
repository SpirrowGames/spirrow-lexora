"""Grammars for ``POST /v1/syntax/units`` and the ``grammar_versions`` it reports (SU-4).

Design v3.9 §1 (T-syntax-units-api msg-1227): "Tree-sitter grammars are new dependencies for
Lexora, so PR-1 pins their versions." Each grammar is a PyPI wheel pinned with ``==`` in
``pyproject.toml`` and locked in ``uv.lock``. Nothing is fetched at run time: the grammars are
installed with the service (msg-9184 item 3, transcribed in the spec's msg-1215).

The response's ``grammar_versions`` is ``{lang: version}`` (contract docstring of mindwire's
``syntax_client.py`` @ 1baa392). The version reported for a language is the installed
distribution's version, read from package metadata, so it cannot drift from what is actually
loaded. ``tests/syntax/test_grammars.py::test_grammar_versions_match_pyproject_pins`` pins that
the reported versions equal the ``==`` pins in ``pyproject.toml``.

A path whose extension is not in :data:`EXTENSIONS` has no grammar; the caller answers
``no_grammar`` for it (whole file). Markdown counts as a language with a grammar (Takahito
2026-11-20, msg-9783 item 4, transcribed in the spec's msg-1222).

This module only maps paths to grammars. Unit selection lives in ``units.py``.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable
from functools import cache
from importlib import metadata

import tree_sitter
import tree_sitter_javascript
import tree_sitter_markdown
import tree_sitter_python
import tree_sitter_ruby
import tree_sitter_typescript

# lang -> (distribution name, function returning the language capsule)
_GRAMMARS: dict[str, tuple[str, Callable[[], object]]] = {
    "python": ("tree-sitter-python", tree_sitter_python.language),
    "javascript": ("tree-sitter-javascript", tree_sitter_javascript.language),
    "typescript": ("tree-sitter-typescript", tree_sitter_typescript.language_typescript),
    "tsx": ("tree-sitter-typescript", tree_sitter_typescript.language_tsx),
    "ruby": ("tree-sitter-ruby", tree_sitter_ruby.language),
    "markdown": ("tree-sitter-markdown", tree_sitter_markdown.language),
}

#: Lower-cased file extension -> language. Matching is on the extension only.
EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".rb": "ruby",
    ".md": "markdown",
    ".markdown": "markdown",
}

LANGUAGES: tuple[str, ...] = tuple(_GRAMMARS)


def language_for_path(path: str) -> str | None:
    """The language for ``path``, or ``None`` when it has no grammar (``no_grammar``)."""
    _, ext = posixpath.splitext(path.replace("\\", "/"))
    return EXTENSIONS.get(ext.lower())


@cache
def get_language(lang: str) -> tree_sitter.Language:
    """The tree-sitter ``Language`` for ``lang``. ``KeyError`` for an unknown language."""
    _, loader = _GRAMMARS[lang]
    return tree_sitter.Language(loader())


def new_parser(lang: str) -> tree_sitter.Parser:
    """A fresh parser for ``lang`` (parsers are not shared across calls)."""
    return tree_sitter.Parser(get_language(lang))


@cache
def _grammar_versions() -> tuple[tuple[str, str], ...]:
    return tuple((lang, metadata.version(dist)) for lang, (dist, _) in _GRAMMARS.items())


def grammar_versions() -> dict[str, str]:
    """``{lang: version}`` of every grammar this service can parse with (a fresh dict on
    every call, so a caller mutating it cannot change what later callers see)."""
    return dict(_grammar_versions())


def grammar_distributions() -> dict[str, str]:
    """``{lang: distribution name}``; used by the tests to check the pins."""
    return {lang: dist for lang, (dist, _) in _GRAMMARS.items()}
