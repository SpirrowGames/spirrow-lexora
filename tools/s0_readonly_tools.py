"""Read-only executor for the S0 measurement harness (T-naysayer-tool-roundtrip-s0).

In S0 stage 2 Lexora relays ``read_file`` / ``grep`` / ``list`` back to the
caller as ``tool_use`` blocks (``src/lexora/backends/codex_tool_relay.py``);
codex itself never runs them. The S0 harness is that caller, and this module
is the part of it that actually touches the filesystem. It runs OUTSIDE the
codex sandbox, so it is the one place where a read of ``auth.json`` could
happen. Bohr msg-1348 §1' made it a precondition of the measurement that a
read aimed at ``codex_home``, ``auth.json``, a path outside the readable
roots, or a symlink leading outside them is refused, pinned by tests.

Scope (msg-1336 A / msg-1334): only the synthetic fixtures and an exported
tree of ``spirrow-lexora@d8df116`` are readable, read-only. Paths are virtual
and relative: ``<root-name>/<path inside the root>``.

Refusals raise :class:`ToolRefused`; each ``reason`` code below is pinned in
``tests/test_s0_readonly_tools.py`` (the test named next to it):

- ``path_invalid`` -- absolute, drive-qualified, backslash, NUL or empty
  path (``test_refuses_absolute_and_malformed_paths``).
- ``path_traversal`` -- a ``..`` component
  (``test_refuses_dotdot_traversal``).
- ``unknown_root`` -- the first component names no configured root
  (``test_refuses_unknown_root``).
- ``path_denied`` -- any component named ``auth.json`` or ``.codex``, or a
  resolved path inside a denied directory such as ``codex_home``
  (``test_refuses_auth_json_and_codex_home``).
- ``path_outside_roots`` -- the path resolves, through a symlink, outside its
  root (``test_refuses_symlink_escape``).
- ``not_found`` -- nothing at the path, or the wrong kind of entry.
- ``pattern_invalid`` -- an empty ``grep`` pattern.

A root that contains, equals, or lies inside a denied directory is refused
when the tree is built (``test_root_overlapping_denied_dir_is_refused``), so
``codex_home`` cannot be made readable by configuration. ``grep`` and
``list`` never return an entry that a direct ``read_file`` would refuse
(``test_grep_and_list_skip_denied_and_escaping_entries``). That includes an
entry whose own name is denied even when it is a symlink to a permitted file:
the unresolved name is checked before the entry is resolved, and a file
reached twice through symlinks is searched once
(``test_grep_skips_denied_name_symlink_to_permitted_file``).

``grep`` matches a literal substring, not a regular expression (PR #137 gate
round 1, objection 2): a caller-supplied pattern is never compiled, so it
cannot occupy this executor -- which runs outside the codex sandbox -- with
catastrophic backtracking. A pattern such as ``(a+)+$`` is searched for as
those six characters (``test_grep_pattern_is_literal_not_regex``).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: File and directory names never served, wherever they appear.
DENIED_NAMES: frozenset[str] = frozenset({"auth.json", ".codex"})

#: Output bounds. A result larger than these is cut and says so.
MAX_READ_BYTES = 64 * 1024
MAX_GREP_MATCHES = 200
MAX_LIST_ENTRIES = 500
MAX_GREP_LINE_CHARS = 400
_BINARY_PROBE_BYTES = 8192


class ToolRefused(Exception):
    """A tool call the harness will not execute. ``reason`` is a code from
    the module docstring; the offending path is never echoed back."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _real(p: Path) -> Path:
    return Path(os.path.realpath(p))


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class _Resolved:
    root_name: str
    root: Path
    real: Path


class ReadOnlyTree:
    """The readable world of one S0 measurement run.

    ``roots`` maps a root name (the first virtual path component) to a
    directory. ``denied_dirs`` lists directories that must never be read,
    at minimum the measurement ``codex_home`` and the production one.
    """

    def __init__(self, roots: Mapping[str, Path], denied_dirs: Sequence[Path]) -> None:
        if not roots:
            raise ValueError("at least one root is required")
        denied = [_real(Path(d)) for d in denied_dirs]
        resolved: dict[str, Path] = {}
        for name, path in roots.items():
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                raise ValueError("invalid root name")
            real = _real(Path(path))
            if not real.is_dir():
                raise ValueError(f"root {name!r} is not a directory")
            for d in denied:
                if _inside(real, d) or _inside(d, real):
                    raise ValueError(f"root {name!r} overlaps a denied directory")
            resolved[name] = real
        self._roots = resolved
        self._denied = denied

    # -- path handling -------------------------------------------------

    def _check_real(self, real: Path, root: Path) -> None:
        if not _inside(real, root):
            raise ToolRefused("path_outside_roots")
        for d in self._denied:
            if _inside(real, d):
                raise ToolRefused("path_denied")
        if any(part in DENIED_NAMES for part in real.relative_to(root).parts):
            raise ToolRefused("path_denied")

    def resolve(self, vpath: str) -> _Resolved:
        if not isinstance(vpath, str) or not vpath or "\x00" in vpath or "\\" in vpath:
            raise ToolRefused("path_invalid")
        if vpath.startswith("/") or re.match(r"^[A-Za-z]:", vpath):
            raise ToolRefused("path_invalid")
        parts = [p for p in vpath.split("/") if p not in ("", ".")]
        if not parts:
            raise ToolRefused("path_invalid")
        if ".." in parts:
            raise ToolRefused("path_traversal")
        if any(p in DENIED_NAMES for p in parts):
            raise ToolRefused("path_denied")
        root_name, rest = parts[0], parts[1:]
        root = self._roots.get(root_name)
        if root is None:
            raise ToolRefused("unknown_root")
        real = _real(root.joinpath(*rest))
        self._check_real(real, root)
        return _Resolved(root_name, root, real)

    def _vpath(self, r: _Resolved, real: Path) -> str:
        rel = real.relative_to(r.root).as_posix()
        return r.root_name if rel == "." else f"{r.root_name}/{rel}"

    def _servable(self, entry: Path, root: Path) -> Path | None:
        """The real path of ``entry`` if serving it is allowed, else None."""
        try:
            real = _real(entry)
            self._check_real(real, root)
        except ToolRefused:
            return None
        return real

    # -- the three tools -----------------------------------------------

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> dict[str, Any]:
        r = self.resolve(path)
        if not r.real.is_file():
            raise ToolRefused("not_found")
        data = r.real.read_bytes()
        if b"\x00" in data[:_BINARY_PROBE_BYTES]:
            return {"path": self._vpath(r, r.real), "binary": True, "content": ""}
        lines = data.decode("utf-8", errors="replace").splitlines(keepends=True)
        lo = (start_line or 1) - 1
        hi = end_line if end_line is not None else len(lines)
        text = "".join(lines[lo:hi])
        truncated = len(text.encode("utf-8")) > MAX_READ_BYTES
        if truncated:
            text = text.encode("utf-8")[:MAX_READ_BYTES].decode("utf-8", errors="ignore")
        return {"path": self._vpath(r, r.real), "start_line": lo + 1, "content": text, "truncated": truncated}

    def _walk_files(self, r: _Resolved) -> list[Path]:
        if r.real.is_file():
            return [r.real]
        out: list[Path] = []
        seen: set[Path] = set()
        for dirpath, dirnames, filenames in os.walk(r.real, followlinks=False):
            here = Path(dirpath)
            dirnames[:] = sorted(d for d in dirnames if d not in DENIED_NAMES and not (here / d).is_symlink())
            for f in sorted(filenames):
                # The entry's own (unresolved) name first: a symlink named
                # auth.json is refused by read_file even when it points at a
                # permitted file, so it must not be searched either.
                if f in DENIED_NAMES:
                    continue
                real = self._servable(here / f, r.root)
                if real is not None and real.is_file() and real not in seen:
                    seen.add(real)
                    out.append(real)
        return out

    def grep(self, pattern: str, path_prefix: str | None = None, cursor: str | None = None) -> dict[str, Any]:
        if not isinstance(pattern, str) or not pattern:
            raise ToolRefused("pattern_invalid")
        starts = [self.resolve(path_prefix)] if path_prefix else [self.resolve(n) for n in sorted(self._roots)]
        skip = _cursor(cursor)
        matches: list[dict[str, Any]] = []
        seen = 0
        for r in starts:
            for f in self._walk_files(r):
                data = f.read_bytes()
                if b"\x00" in data[:_BINARY_PROBE_BYTES]:
                    continue
                for no, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                    if pattern not in line:
                        continue
                    seen += 1
                    if seen <= skip:
                        continue
                    if len(matches) == MAX_GREP_MATCHES:
                        return {"matches": matches, "next_cursor": str(skip + len(matches))}
                    matches.append({"path": self._vpath(r, f), "line": no, "text": line[:MAX_GREP_LINE_CHARS]})
        return {"matches": matches, "next_cursor": None}

    def list(self, path: str, cursor: str | None = None) -> dict[str, Any]:
        r = self.resolve(path)
        if not r.real.is_dir():
            raise ToolRefused("not_found")
        entries: list[dict[str, Any]] = []
        for child in sorted(r.real.iterdir()):
            if child.name in DENIED_NAMES:
                continue
            real = self._servable(child, r.root)
            if real is None:
                continue
            entries.append({"name": child.name, "kind": "dir" if real.is_dir() else "file"})
        skip = _cursor(cursor)
        page = entries[skip : skip + MAX_LIST_ENTRIES]
        nxt = skip + len(page)
        return {"path": self._vpath(r, r.real), "entries": page, "next_cursor": str(nxt) if nxt < len(entries) else None}

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Run one tool call already validated by
        ``codex_tool_relay.validate_tool_input``."""
        if name == "read_file":
            return self.read_file(arguments["path"], arguments.get("start_line"), arguments.get("end_line"))
        if name == "grep":
            return self.grep(arguments["pattern"], arguments.get("path_prefix"), arguments.get("cursor"))
        if name == "list":
            return self.list(arguments["path"], arguments.get("cursor"))
        raise ToolRefused("unknown_tool")


def _cursor(cursor: str | None) -> int:
    if cursor is None:
        return 0
    if not cursor.isdigit():
        raise ToolRefused("cursor_invalid")
    return int(cursor)
