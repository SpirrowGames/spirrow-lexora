"""F-DA3 (SU-6): the #525 case, on the real ``core.py`` of spirrow-mindwire #525.

Approved wording (design v3.11 Obj-15-2, transcribed at ``docs/design/syntax-units-spec.md``
1206 @ blob ``1f0c108``):

    In the widened input for #525's ``core.py``, no ``Conductor`` class member that the change
    doesn't touch is pulled in by a whole-class fallback. The bodies of methods that contain a
    change are units under D-A' and are included as expected.

No size is asserted: v3.10 (msg-9801, spec 1154) dropped the 22k/197k figure.

Fixture provenance (the fixture file carries no header, so its bytes and line numbers are the
real ones; Obj-20-2 of this thread):

- source: ``SpirrowGames/spirrow-mindwire`` pull request #525
  (``feature/auto-gate-qualified-thread-line``), merged into ``develop`` by merge commit
  ``3f5b4ef9268d8d6dee11ccd8d49070e7b7daf8fd``.
- head commit: ``db07efbacd6a58dcf280eff31b2b342a1e48c282``; base (merge-base of the head and
  the merge commit's first parent): ``717d9bab93a9608d64c86c41c922a7cd5c0c09fc``.
- file: ``src/spirrow_mindwire/conductor/core.py``; blob at head
  ``a21133045f3a9506ebee43b367f816f38f00aa3d`` (base blob
  ``84f37ac180cc757eb7b2df2c78cb9a505d55b78e``).
- copied 2026-12-25 by Heisenberg with ``git show <head>:<file>`` after ``git fetch`` of the PR
  head from GitHub. ``HUNKS`` below is ``git diff -U0 <base> <head> -- <file>``.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import pytest

from lexora.syntax.contract import FileStatus, SpanAnchor
from lexora.syntax.units import select_units

# Stored as ``core.py.snapshot`` so the gate's ``.naysayer-ignore`` can name it (``.py`` is never
# excludable); it is read as bytes only, never imported or run. The logical language is passed to
# ``select_units`` explicitly (``"python"``), never derived from this path's suffix.
FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "mindwire_525" / "core.py.snapshot"
HEAD_BLOB_SHA = "a21133045f3a9506ebee43b367f816f38f00aa3d"

# ``git diff -U0 717d9ba db07efb -- src/spirrow_mindwire/conductor/core.py``: the hunk headers.
# ``_head_span`` derives the head-side lines each adds from the header itself, so the recorded
# diff and the exercised input are one representation. The one deletion (base 3561) is replaced
# in place by head 3577-3582, so it is covered by that span; there is no pure-deletion gap.
HUNKS: list[str] = [
    "@@ -108,0 +109 @@",  # import, module level (outside Conductor)
    "@@ -592,0 +594 @@ class Conductor:",  # __init__ parameter
    "@@ -699,0 +702,4 @@ class Conductor:",  # __init__ body
    "@@ -3521,0 +3528,10 @@ class Conductor:",  # new _resolve_pr_project
    "@@ -3561 +3577,6 @@ class Conductor:",  # call site edit
]


def _head_span(header: str) -> tuple[int, int]:
    """Head-side ``(first, last)`` line of a ``-U0`` hunk header: the only coordinate source."""
    m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", header)
    assert m, header
    start, count = int(m.group(1)), int(m.group(2) or 1)
    assert count > 0, f"pure deletion has no head span: {header}"
    return start, start + count - 1


SPANS: list[tuple[int, int]] = [_head_span(h) for h in HUNKS]


def _git_blob_sha(data: bytes) -> str:
    # independent of lexora.syntax.contract.git_blob_sha on purpose
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


@pytest.fixture(scope="module")
def source() -> str:
    # fail closed: a missing fixture fails here, it never skips
    assert FIXTURE.is_file(), f"fixture missing: {FIXTURE}"
    data = FIXTURE.read_bytes()
    assert _git_blob_sha(data) == HEAD_BLOB_SHA, "fixture is not #525's head core.py"
    return data.decode("utf-8")


@pytest.fixture(scope="module")
def conductor_members(source: str) -> list[tuple[str, int, int]]:
    """``(name, first, last)`` of each direct member of ``class Conductor``, from ``ast``.

    ``first`` includes decorators. Derived from the fixture only, not from ``units.py``.
    """
    tree = ast.parse(source)
    (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Conductor"]
    out = []
    for m in cls.body:
        first = min([m.lineno] + [d.lineno for d in getattr(m, "decorator_list", [])])
        name = getattr(m, "name", None) or f"<{type(m).__name__}@{m.lineno}>"
        assert m.end_lineno is not None
        out.append((name, first, m.end_lineno))
    return out


@pytest.fixture(scope="module")
def plus_lines() -> set[int]:
    return {ln for lo, hi in SPANS for ln in range(lo, hi + 1)}


@pytest.fixture(scope="module")
def returned_lines(source: str) -> set[int]:
    units = select_units(source, "python", [SpanAnchor(start=lo, end=hi) for lo, hi in SPANS])
    assert units.status is FileStatus.OK
    return {ln for r in units.ranges for ln in range(r.start, r.end + 1)}


def _split(members, plus):
    changed = [m for m in members if any(m[1] <= ln <= m[2] for ln in plus)]
    untouched = [m for m in members if m not in changed]
    return changed, untouched


def test_fixture_is_the_real_head_file(source: str) -> None:
    # every hunk's added head lines are where the diff says they are
    lines = source.splitlines()
    assert lines[109 - 1] == "from ..repo_projects import PrProject, RepoProjectMap"
    assert lines[594 - 1].strip() == "repo_projects: Callable[[], RepoProjectMap] | None = None,"
    assert lines[705 - 1].strip() == "self._repo_projects = repo_projects"
    assert lines[3528 - 1].strip() == "def _resolve_pr_project(self, pr: PrRef) -> PrProject:"
    assert lines[3577 - 1].strip() == "thread_project=self._thread_ref.project_id,"


def test_expected_split_of_conductor_members(conductor_members, plus_lines) -> None:
    changed, untouched = _split(conductor_members, plus_lines)
    # __init__ (594, 702-705), the new _resolve_pr_project (3528-3536) and the method holding
    # the 3577-3582 call-site edit. Line 3537 is the blank line between the two members.
    assert [(m[0], m[1], m[2]) for m in changed] == [
        ("__init__", 574, 824),
        ("_resolve_pr_project", 3528, 3536),
        ("_post_if_pr_settled", 3538, 3587),
    ]
    assert len(conductor_members) == 63 and len(untouched) == 60


def test_fda3_changed_method_bodies_are_whole(conductor_members, plus_lines, returned_lines):
    """(a) The union of returned lines covers each changed method from signature to last line."""
    changed, _ = _split(conductor_members, plus_lines)
    for name, first, last in changed:
        missing = set(range(first, last + 1)) - returned_lines
        assert not missing, f"{name} {first}-{last}: lines not returned {sorted(missing)[:10]}"


def test_fda3_untouched_members_are_absent(conductor_members, plus_lines, returned_lines):
    """(b) No untouched ``Conductor`` member shares any line with the returned lines."""
    _, untouched = _split(conductor_members, plus_lines)
    leaked = [(n, a, b) for n, a, b in untouched if returned_lines & set(range(a, b + 1))]
    assert not leaked, f"untouched members pulled in: {leaked[:10]}"


def test_fda3_no_whole_class_fallback(source, conductor_members, returned_lines) -> None:
    """(c) Neither the whole class body nor the whole file is returned."""
    body = set(range(conductor_members[0][1], conductor_members[-1][2] + 1))
    assert not body <= returned_lines
    assert len(returned_lines) < len(source.splitlines())
