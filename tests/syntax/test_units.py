"""SU-3: unit selection (D-A', closure, check C; AC-2/AC-6; F-C0, F-C1, F-ERR, F-DA1, F-DA2).

Expected ranges are written by hand from the fixture text (AC-2(a)); the Python range check
(AC-2(b)) uses only ``ast`` / ``tokenize`` from the standard library, not the service's parser.
"""

from __future__ import annotations

import ast
import io
import tokenize

import pytest

from lexora.syntax.contract import FileStatus, GapAnchor, SpanAnchor
from lexora.syntax.units import select_units


def _ranges(content: str, lang: str, anchors: list) -> list[tuple[int, int]]:
    res = select_units(content, lang, anchors)
    assert res.status is FileStatus.OK
    return [(r.start, r.end) for r in res.ranges]


def span(a: int, b: int | None = None) -> SpanAnchor:
    return SpanAnchor(start=a, end=a if b is None else b)


def gap(k: int) -> GapAnchor:
    return GapAnchor(gap_after=k)


# ---- AC-6 / v3.4 fixtures -------------------------------------------------

F_C1 = "if (x) {\n  function f() {\n    return 1;\n  } } else {\n  g();\n}\n"


def test_f_c1_c_fails_then_extends_to_whole_if() -> None:
    # the change is inside f (line 3); the first unit is f (2-4); final range is the if (1-6)
    assert _ranges(F_C1, "javascript", [span(3)]) == [(1, 6)]


def test_f_c0_same_line_class_header() -> None:
    # `class A: value = 1`: the result is line 1, and C passes
    assert _ranges("class A: value = 1\n", "python", [span(1)]) == [(1, 1)]


def test_f_err_invalid_syntax_is_unparsed() -> None:
    res = select_units("class A: def f(): …\n", "python", [span(1)])
    assert res.status is FileStatus.UNPARSED
    assert res.ranges == ()


EINSTEIN_IF = "def f(x):\n    if (\n        x\n    ):\n        return 1\n    return 2\n\n\ny = 3\n"


def test_einstein_multiline_if_condition() -> None:
    # a change in the condition: the innermost function, lines 1-6
    assert _ranges(EINSTEIN_IF, "python", [span(3)]) == [(1, 6)]


COMMENT_BLANK = "def f():\n    # note\n\n    return 1\n\n\nz = 0\n"


def test_comment_and_blank_between_header_and_body() -> None:
    assert _ranges(COMMENT_BLANK, "python", [span(4)]) == [(1, 4)]


RUBY = "class Example\ndef a\n1\nend\n\ndef b\n2\nend\nend\n"


def test_ruby_class_example_without_indentation() -> None:
    res = select_units(RUBY, "ruby", [span(7)])
    assert [(r.start, r.end) for r in res.ranges] == [(6, 8)]
    assert res.ranges[0].heading == "class Example"


TOP_IF = "if a:\n    x = 1\n    y = 2\nelse:\n    z = 3\n"


def test_deletion_before_else_in_top_level_if_takes_whole_if() -> None:
    # the line before `else:` was deleted: the gap sits between head lines 3 and 4
    assert _ranges(TOP_IF, "python", [gap(3)]) == [(1, 5)]


TOP = "a = 1\n\nb = 2\n"


def test_deletion_between_top_level_statements_has_no_context() -> None:
    assert _ranges(TOP, "python", [gap(1)]) == []


def test_deletion_at_start_and_end_of_file_has_no_context() -> None:
    assert _ranges(TOP, "python", [gap(0)]) == []
    assert _ranges(TOP, "python", [gap(3)]) == []


# ---- D-A' (v3.9 §2) ----------------------------------------------------------

CLS = (
    "class C:\n"  # 1
    "    def a(self):\n"  # 2
    "        return 1\n"  # 3
    "\n"  # 4
    "    def b(self):\n"  # 5
    "        return 2\n"  # 6
    "\n"  # 7
    "    k = 3\n"  # 8
)


def test_change_in_method_takes_only_that_method_with_class_heading() -> None:
    res = select_units(CLS, "python", [span(6)])
    assert [(r.start, r.end) for r in res.ranges] == [(5, 6)]
    assert res.ranges[0].heading == "class C:"


def test_change_in_first_method_does_not_take_the_class_header() -> None:
    # PR #151 gate round 1, Obj-1: the class-body block starts on the first method's line
    res = select_units(CLS, "python", [span(3)])
    assert [(r.start, r.end) for r in res.ranges] == [(2, 3)]
    assert res.ranges[0].heading == "class C:"


DECORATED_CLS = "@dataclass\nclass C:\n    x: int\n    y: int\n"


def test_decorated_class_decorator_change_takes_only_prefix_and_header() -> None:
    # Obj-2: the decorated_definition wrapper is not taken whole (D-A')
    assert _ranges(DECORATED_CLS, "python", [span(1)]) == [(1, 2)]


def test_decorated_class_member_change_takes_only_that_member() -> None:
    res = select_units(DECORATED_CLS, "python", [span(4)])
    assert [(r.start, r.end) for r in res.ranges] == [(4, 4)]
    assert res.ranges[0].heading == "class C:"


NESTED_DECORATED_CLS = (
    "class Outer:\n"  # 1
    "    @dataclass\n"  # 2
    "    class Inner:\n"  # 3
    "        x: int\n"  # 4
    "        y: int\n"  # 5
)


def test_nested_decorated_class_decorator_change_takes_prefix_and_header() -> None:
    # round-2 Obj-1: the decorated_definition member of Outer reaches the header-only path
    res = select_units(NESTED_DECORATED_CLS, "python", [span(2)])
    assert [(r.start, r.end) for r in res.ranges] == [(2, 3)]
    assert res.ranges[0].heading == "class Outer:"


def test_nested_decorated_class_member_change_takes_only_that_member() -> None:
    res = select_units(NESTED_DECORATED_CLS, "python", [span(5)])
    assert [(r.start, r.end) for r in res.ranges] == [(5, 5)]
    assert res.ranges[0].heading == "class Outer: > class Inner:"


DECLARE_CLS = "declare class C {\n  a(): void;\n  b(): void;\n}\n"
EXPORT_DECLARE_CLS = "export declare class C {\n  a(): void;\n  b(): void;\n}\n"


@pytest.mark.parametrize("src", [DECLARE_CLS, EXPORT_DECLARE_CLS])
def test_ambient_class_header_change_takes_only_the_header(src: str) -> None:
    # round-2 Obj-2: `declare` / `export declare` wrapper chains are not taken whole (D-A')
    assert _ranges(src, "typescript", [span(1)]) == [(1, 1)]


@pytest.mark.parametrize("src", [DECLARE_CLS, EXPORT_DECLARE_CLS])
def test_ambient_class_member_change_takes_only_that_member(src: str) -> None:
    res = select_units(src, "typescript", [span(3)])
    assert [(r.start, r.end) for r in res.ranges] == [(3, 3)]
    assert res.ranges[0].heading == src.splitlines()[0]


EXPORT_CLS = "export class C {\n  a() {\n    return 1;\n  }\n  b() {\n    return 2;\n  }\n}\n"


def test_export_class_header_change_takes_only_the_header() -> None:
    # Obj-2: check C meets the `export` keyword; the export_statement is not taken whole
    assert _ranges(EXPORT_CLS, "javascript", [span(1)]) == [(1, 1)]


def test_export_class_method_change_takes_only_that_method() -> None:
    res = select_units(EXPORT_CLS, "javascript", [span(6)])
    assert [(r.start, r.end) for r in res.ranges] == [(5, 7)]
    assert res.ranges[0].heading == "export class C {"


CLS_COMMENT = (
    "class C:\n"  # 1
    "    def a(self):\n"  # 2
    "        return 1\n"  # 3
    "    # explanation\n"  # 4
    "    def b(self):\n"  # 5
    "        return 2\n"  # 6
)


def test_f_da1_addition_on_comment_line_between_methods_has_no_context() -> None:
    # Obj-3: a standalone comment between members is not a member
    assert _ranges(CLS_COMMENT, "python", [span(4)]) == []


# ---- TypeScript / TSX (gate round 1, Obj-4) ----------------------------------

TS_IFACE = "interface I {\n  a: number;\n  b(): string;\n  c: boolean;\n}\n"


def test_typescript_interface_member_is_taken_alone() -> None:
    res = select_units(TS_IFACE, "typescript", [span(3)])
    assert [(r.start, r.end) for r in res.ranges] == [(3, 3)]
    assert res.ranges[0].heading == "interface I {"


TS_ABSTRACT = "abstract class A {\n  abstract f(): void;\n  g() {\n    return 1;\n  }\n}\n"


def test_typescript_abstract_method_signature_is_taken_alone() -> None:
    res = select_units(TS_ABSTRACT, "typescript", [span(2)])
    assert [(r.start, r.end) for r in res.ranges] == [(2, 2)]
    assert res.ranges[0].heading == "abstract class A {"


TSX_APP = (
    "function App() {\n"  # 1
    "  return (\n"  # 2
    "    <div>\n"  # 3
    "      <span>hi</span>\n"  # 4
    "    </div>\n"  # 5
    "  );\n"  # 6
    "}\n"  # 7
    "\n"  # 8
    "function Other() {\n"  # 9
    "  return 1;\n"  # 10
    "}\n"  # 11
)


def test_tsx_function_with_multiline_jsx_is_taken_whole_without_sibling() -> None:
    res = select_units(TSX_APP, "tsx", [span(4)])
    assert [(r.start, r.end) for r in res.ranges] == [(1, 7)]
    assert res.ranges[0].heading == ""


def test_change_on_class_member_outside_methods_takes_that_member() -> None:
    assert _ranges(CLS, "python", [span(8)]) == [(8, 8)]


def test_f_da1_addition_on_blank_line_between_methods_has_no_context() -> None:
    res = select_units(CLS, "python", [span(4)])
    assert res.ranges == ()


def test_f_da2_deletion_between_methods_has_no_context() -> None:
    assert _ranges(CLS, "python", [gap(4)]) == []


def test_class_body_is_never_taken_whole() -> None:
    for anchors in ([span(3)], [span(6)], [span(8)], [gap(4)]):
        for a, b in _ranges(CLS, "python", anchors):
            assert not (a <= 1 and b >= 8)


# ---- closure ---------------------------------------------------------------

JS_SAME_LINE = "function first() {\n  return 1;\n} function second() {\n  return 2;\n}\n"


def test_closure_adds_node_starting_on_a_selected_line() -> None:
    # `second` starts on `first`'s last line, so all of `second` is added
    assert _ranges(JS_SAME_LINE, "javascript", [span(2)]) == [(1, 5)]


def test_multiple_anchors_give_disjoint_ascending_ranges() -> None:
    src = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
    assert _ranges(src, "python", [span(6), span(2)]) == [(1, 2), (5, 6)]


def test_decorated_function_includes_its_decorators() -> None:
    src = "@dec\ndef f():\n    return 1\n"
    assert _ranges(src, "python", [span(3)]) == [(1, 3)]


# ---- Markdown (v3.5 §1) ---------------------------------------------------

MD = (
    "# Title\n"  # 1
    "\n"  # 2
    "para one\n"  # 3
    "line two\n"  # 4
    "\n"  # 5
    "- a\n"  # 6
    "- b\n"  # 7
    "\n"  # 8
    "```py\n"  # 9
    "x = 1\n"  # 10
    "```\n"  # 11
)


def test_markdown_paragraph() -> None:
    res = select_units(MD, "markdown", [span(4)])
    assert [(r.start, r.end) for r in res.ranges] == [(3, 4)]
    assert res.ranges[0].heading == "# Title"


def test_markdown_list_is_taken_whole() -> None:
    assert _ranges(MD, "markdown", [span(7)]) == [(6, 7)]


def test_markdown_fenced_code_block() -> None:
    assert _ranges(MD, "markdown", [span(10)]) == [(9, 11)]


def test_markdown_heading_change_takes_only_the_heading() -> None:
    assert _ranges(MD, "markdown", [span(1)]) == [(1, 1)]


# ---- AC-2(b): Python range check, independent of the service -------------------


def _comment_or_blank_lines(src: str) -> set[int]:
    code_lines: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
        ):
            continue
        code_lines.update(range(tok.start[0], tok.end[0] + 1))
    n = src.count("\n")
    return {ln for ln in range(1, n + 1) if ln not in code_lines}


def _covering_stmts(node: ast.AST):
    """Direct child statements of ``node``, plus the statements of any nested class.

    Only an intervening ``ClassDef`` is descended into (a nested class's member counts as
    covering its outer class's line); every other statement must be covered by a complete
    direct child, so a hunk truncating nested control flow still fails
    (``test_ac2b_checker_rejects_truncated_nested_control_flow``).
    """
    for c in ast.iter_child_nodes(node):
        if isinstance(c, ast.stmt):
            yield c
            if isinstance(c, ast.ClassDef):
                yield from _covering_stmts(c)


def _check_python(src: str, changed: set[int], hunks: list[tuple[int, int]]) -> None:
    tree = ast.parse(src)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    # (i) every changed line's innermost function lies inside one hunk
    for ln in changed:
        inner = [f for f in funcs if f.lineno <= ln <= (f.end_lineno or f.lineno)]
        if inner:
            f = max(inner, key=lambda n: n.lineno)
            start = min([f.lineno] + [d.lineno for d in f.decorator_list])
            assert any(a <= start and (f.end_lineno or 0) <= b for a, b in hunks), (ln, hunks)
    # (ii) a statement overlapping a hunk without being inside it: each of its lines in the
    # hunk lies in a direct child statement inside the hunk (or a nested class's member),
    # or is blank / comment-only
    blank = _comment_or_blank_lines(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        s, e = node.lineno, node.end_lineno or node.lineno
        for a, b in hunks:
            if b < s or e < a or (a <= s and e <= b):
                continue
            kids = [c for c in _covering_stmts(node) if a <= c.lineno and (c.end_lineno or 0) <= b]
            for ln in range(max(a, s), min(b, e) + 1):
                ok = ln in blank or any(c.lineno <= ln <= (c.end_lineno or 0) for c in kids)
                assert ok, (type(node).__name__, ln, (a, b))


@pytest.mark.parametrize(
    ("src", "anchors"),
    [
        (EINSTEIN_IF, [span(3)]),
        (COMMENT_BLANK, [span(4)]),
        (TOP_IF, [gap(3)]),
        (TOP_IF, [span(5)]),
        (CLS, [span(3)]),
        (CLS, [span(6)]),
        (CLS_COMMENT, [span(4)]),
        (DECORATED_CLS, [span(4)]),
        (NESTED_DECORATED_CLS, [span(5)]),
        (CLS, [span(8)]),
        ("class A: value = 1\n", [span(1)]),
        ("def a():\n    if x:\n        y()\n    else:\n        z()\n", [span(5)]),
    ],
)
def test_ac2b_python_range_check(src: str, anchors: list) -> None:
    hunks = _ranges(src, "python", anchors)
    changed = {
        ln for an in anchors if isinstance(an, SpanAnchor) for ln in range(an.start, an.end + 1)
    }
    _check_python(src, changed, hunks)


def test_ac2b_checker_rejects_truncated_nested_control_flow() -> None:
    # Sensitivity of the independent checker (gate round 3 advisory): a hunk holding only
    # work() inside two nested ifs truncates the outer if, and must be rejected.
    src = "if a:\n    if b:\n        work()\n"
    with pytest.raises(AssertionError):
        _check_python(src, set(), [(3, 3)])
