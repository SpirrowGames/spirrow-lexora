"""Unit selection for ``POST /v1/syntax/units`` (SU-3): D-A', closure and check C.

Sources (all transcribed in ``docs/design/syntax-units-spec.md``):

- G-1⁗ and steps 1-3, 5 (design v3.1, msg-1217); v3.2's step 2 for deletions and step 4
  replaced by check C (msg-1218); wording of C (msg-1219); F-C0 / F-C1 / F-ERR (msg-1220);
  Markdown units (v3.5 §1, msg-1223); D-A' (v3.9 §2, msg-1227).

What one file goes through (:func:`select_units`):

1. Parse. A tree with any ERROR or MISSING node is ``unparsed`` (whole file). This is stricter
   than "an ERROR node over the change": the fallback is always the whole file, so being
   stricter can only send more, never cut a body.
2. Required context per anchor.
   - ``+`` lines (``{"start", "end"}``): for each line, the innermost function or method
     containing it; failing that, the direct members of the innermost enclosing class body
     that contain it (D-A'); failing that, the top-level statements containing it. A line in a
     class that no member contains (blank or comment lines between members) gets no context.
   - deletion gap (``{"gap_after": k}``): the same search, for nodes containing both head lines
     ``k`` and ``k+1``. ``k = 0`` and ``k = n`` have none (v3.2 §2).
   - Markdown: the outermost list containing the line ("A list is taken whole"), else the
     smallest paragraph or fenced code block, else the smallest top-level block in its
     section. A section is a container, like a class.
3. Closure: while a named node starts on a line in S and ends outside S, add its lines.
4. Check C on every run of head-side lines (S plus the ``+`` lines of the anchors): every
   non-whitespace byte must lie in a named node entirely inside the run. If not, add the
   smallest named node containing that byte, close again, and check again.

Containers (classes, class bodies, modules, Markdown sections) are never added whole (D-A':
"The class body as a whole is never added"). When closure or C reaches a container, only its
header lines (its first line up to the line before its body starts) are added, and bytes whose
smallest named node is that container count as covered. This is how this module reads D-A''s
"extend only to the nodes that contain the bytes C found uncovered" for the class header.

The result is S as disjoint 1-based inclusive ranges, ascending, each with the ``@@`` heading:
the header lines of the enclosing classes / functions (Markdown: section headings), outermost
first, joined with ``" > "``.
"""

from __future__ import annotations

from dataclasses import dataclass

import tree_sitter

from lexora.syntax import grammars
from lexora.syntax.contract import Anchor, FileStatus, GapAnchor, SpanAnchor

_JS_FUNCTIONS = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "function_expression",
        "function",
        "generator_function",
        "arrow_function",
        "method_definition",
    }
)
_TS_FUNCTIONS = _JS_FUNCTIONS | frozenset({"abstract_method_signature"})
_FUNCTIONS: dict[str, frozenset[str]] = {
    "python": frozenset({"function_definition"}),
    "javascript": _JS_FUNCTIONS,
    "typescript": _TS_FUNCTIONS,
    "tsx": _TS_FUNCTIONS,
    "ruby": frozenset({"method", "singleton_method"}),
    "markdown": frozenset(),
}
_JS_CONTAINERS = frozenset({"class_declaration", "class"})
_TS_CONTAINERS = _JS_CONTAINERS | frozenset(
    {"abstract_class_declaration", "interface_declaration", "internal_module", "module"}
)
_CONTAINERS: dict[str, frozenset[str]] = {
    "python": frozenset({"class_definition"}),
    "javascript": _JS_CONTAINERS,
    "typescript": _TS_CONTAINERS,
    "tsx": _TS_CONTAINERS,
    "ruby": frozenset({"class", "module", "singleton_class"}),
    "markdown": frozenset({"section"}),
}
# the node that holds a container's members
_BODIES = frozenset({"block", "class_body", "body_statement", "interface_body", "statement_block"})
# declaration wrappers that can wrap a container (decorators, `export`, TypeScript `declare`),
# possibly nested (`export declare class`): treated as the container, with the wrappers'
# prefix lines counted as header lines
_WRAPPERS = frozenset({"decorated_definition", "export_statement", "ambient_declaration"})
_MD_UNITS = frozenset({"paragraph", "fenced_code_block", "indented_code_block"})
_WS = frozenset(b" \t\r\n\f\v")


@dataclass(frozen=True)
class Range:
    start: int
    end: int
    heading: str


@dataclass(frozen=True)
class FileUnits:
    status: FileStatus
    ranges: tuple[Range, ...] = ()


def first_line(node: tree_sitter.Node) -> int:
    return node.start_point.row + 1


def last_line(node: tree_sitter.Node) -> int:
    """1-based last line. A node ending at column 0 of a later row ends on the row before
    (Markdown blocks end at the start of the next line)."""
    end = node.end_point
    if end.column == 0 and end.row > node.start_point.row:
        return end.row
    return end.row + 1


def _runs(lines: set[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for ln in sorted(lines):
        if out and ln == out[-1][1] + 1:
            out[-1] = (out[-1][0], ln)
        else:
            out.append((ln, ln))
    return out


class _File:
    def __init__(self, content: str, lang: str) -> None:
        self.lang = lang
        self.data = content.encode("utf-8")
        self.root = grammars.new_parser(lang).parse(self.data).root_node
        # line_start[i] is the byte offset of 1-based line i; line_start[n + 1] == len(data)
        starts = [0, 0]
        for i, b in enumerate(self.data):
            if b == 0x0A:
                starts.append(i + 1)
        if self.data and not self.data.endswith(b"\n"):
            starts.append(len(self.data))
        self.line_start = starts
        self.n = len(starts) - 2
        self.functions = _FUNCTIONS[lang]
        self.containers = _CONTAINERS[lang]

    # ---- node helpers -------------------------------------------------
    def span(self, node: tree_sitter.Node) -> tuple[int, int]:
        a = first_line(node)
        b = max(a, last_line(node))
        # tree-sitter-markdown blocks can end with blank lines; they are not the node's text
        while (
            b > a
            and not self.data[
                self.line_start[b] : min(self.line_start[b + 1], node.end_byte)
            ].strip()
        ):
            b -= 1
        return a, b

    def depth(self, node: tree_sitter.Node) -> int:
        d = 0
        cur = node.parent
        while cur is not None:
            d += 1
            cur = cur.parent
        return d

    def wrapper_chain(self, node: tree_sitter.Node) -> list[tree_sitter.Node]:
        """The chain of declaration wrappers from ``node`` down to the container it wraps.

        Empty if ``node`` is not a wrapper or the chain does not end in a container.
        """
        chain: list[tree_sitter.Node] = []
        cur = node
        while cur.type in _WRAPPERS:
            nxt = None
            for child in cur.named_children:
                if child.type in self.containers or child.type in _WRAPPERS:
                    nxt = child
                    break
            if nxt is None:
                return []
            chain.append(cur)
            cur = nxt
        if not chain or cur.type not in self.containers:
            return []
        return [*chain, cur]

    def wrapped_container(self, node: tree_sitter.Node) -> tree_sitter.Node | None:
        """The container a (chain of) declaration wrapper(s) wraps, else None."""
        chain = self.wrapper_chain(node)
        return chain[-1] if chain else None

    def is_body(self, node: tree_sitter.Node) -> bool:
        return (
            node.type in _BODIES and node.parent is not None and node.parent.type in self.containers
        )

    def is_container(self, node: tree_sitter.Node) -> bool:
        if node.type in self.containers or self.wrapped_container(node) is not None:
            return True
        return self.is_body(node)

    def container_of(self, node: tree_sitter.Node) -> tree_sitter.Node:
        if node.type in self.containers or node.parent is None:
            return node
        if self.wrapped_container(node) is not None:
            return node
        return node.parent

    def body_of(self, container: tree_sitter.Node) -> list[tree_sitter.Node]:
        for child in container.named_children:
            if child.type in _BODIES:
                return list(child.named_children)
        if self.lang == "markdown":  # the heading is a top-level block of its section
            return list(container.named_children)
        return [c for c in container.named_children if c.type not in ("identifier", "constant")]

    def header_lines(self, container: tree_sitter.Node) -> tuple[int, int]:
        inner = self.wrapped_container(container)
        if inner is not None:  # wrapper prefix up to the wrapped container's header end
            return first_line(container), self.header_lines(inner)[1]
        start = first_line(container)
        members = self.body_of(container)
        body_start = None
        for child in container.named_children:
            if child.type in _BODIES:
                body_start = first_line(child)
                break
        if body_start is None and members:
            body_start = first_line(members[0])
        if body_start is None or body_start <= start:
            return start, start
        return start, body_start - 1

    def containing(self, lo: int, hi: int) -> list[tree_sitter.Node]:
        """Every named node (root excluded) whose line span contains [lo, hi]."""
        out: list[tree_sitter.Node] = []
        stack = list(self.root.named_children)
        while stack:
            node = stack.pop()
            a, b = self.span(node)
            if a <= lo and hi <= b:
                out.append(node)
                stack.extend(node.named_children)
        return out

    def _members_containing(
        self, container: tree_sitter.Node, lo: int, hi: int
    ) -> list[tree_sitter.Node]:
        out = []
        for m in self.body_of(container):
            a, b = self.span(m)
            if m.is_extra or m.type == "comment":  # comments between members: no context
                continue
            if a <= lo and hi <= b and m.type not in self.containers:
                out.append(m)
        return out

    # ---- step 2 ---------------------------------------------------------
    def required(self, lo: int, hi: int) -> list[tree_sitter.Node]:
        found = self.containing(lo, hi)
        if not found:
            return []
        if self.lang == "markdown":
            lists = [n for n in found if n.type == "list"]
            if lists:
                return [min(lists, key=self.depth)]
            units = [n for n in found if n.type in _MD_UNITS]
            if units:
                return [max(units, key=self.depth)]
        else:
            funcs = [n for n in found if n.type in self.functions]
            if funcs:
                node = max(funcs, key=self.depth)
                if node.parent is not None and node.parent.type == "decorated_definition":
                    return [node.parent]
                return [node]
        conts = [n for n in found if n.type in self.containers]
        if conts:
            # D-A': members of the innermost enclosing class body; none -> no context
            return self._members_containing(max(conts, key=self.depth), lo, hi)
        return [n for n in self.root.named_children if n in found]

    # ---- steps 3 and 4 ---------------------------------------------------
    def add_node(self, s: set[int], node: tree_sitter.Node, accepted: set[int]) -> None:
        if node.id == self.root.id:
            s.update(range(1, self.n + 1))
            return
        if self.is_container(node):
            cont = self.container_of(node)
            a, b = self.header_lines(cont)
            accepted.add(cont.id)
            for link in self.wrapper_chain(cont):
                accepted.add(link.id)
            s.update(range(a, b + 1))
            return
        a, b = self.span(node)
        s.update(range(a, b + 1))

    def close(self, s: set[int], accepted: set[int]) -> None:
        changed = True
        while changed:
            changed = False
            stack = list(self.root.named_children)
            while stack:
                node = stack.pop()
                stack.extend(node.named_children)
                a, b = self.span(node)
                if a not in s or all(ln in s for ln in range(a, b + 1)):
                    continue
                if self.is_body(node):
                    # a body wrapper starting on a member's line is not a reason to add the
                    # class header; uncovered header bytes are left to check C
                    continue
                if self.is_container(node) and self.container_of(node).id in accepted:
                    continue
                before = (len(s), len(accepted))
                self.add_node(s, node, accepted)
                if (len(s), len(accepted)) != before:
                    changed = True

    def uncovered_byte(self, lo: int, hi: int, accepted: set[int]) -> int | None:
        b0, b1 = self.line_start[lo], self.line_start[hi + 1]
        covered = bytearray(b1 - b0)
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.end_byte <= b0 or node.start_byte >= b1:
                continue
            if node.is_named and node.id != self.root.id:
                a, b = self.span(node)
                if lo <= a and b <= hi:
                    for i in range(max(node.start_byte, b0), min(node.end_byte, b1)):
                        covered[i - b0] = 1
                    continue
            stack.extend(node.children)
        for i in range(b0, b1):
            if covered[i - b0] or self.data[i] in _WS:
                continue
            node = self.root.named_descendant_for_byte_range(i, i + 1)
            if node is not None and self.is_body(node) and self.data[i] in b";,":
                continue  # a member separator directly in a class / interface body
            if node is not None and self.is_container(node):
                if self.container_of(node).id in accepted:
                    continue
            return i
        return None

    def heading(self, line: int) -> str:
        parts = []
        for anc in sorted(self.containing(line, line), key=self.depth):
            if self.lang == "markdown":
                if anc.type == "section" and anc.named_children:
                    h = anc.named_children[0]
                    parts.append(self._line_text(first_line(h)).strip())
            elif anc.type in self.containers or anc.type in self.functions:
                if first_line(anc) != line:
                    parts.append(self._line_text(first_line(anc)).strip())
        return " > ".join(p for p in parts if p)

    def _line_text(self, line: int) -> str:
        raw = self.data[self.line_start[line] : self.line_start[line + 1]]
        return raw.decode("utf-8", "replace").rstrip("\n")


def select_units(content: str, lang: str, anchors: list[Anchor]) -> FileUnits:
    """Select units for one file whose anchors are already checked to be in range."""
    f = _File(content, lang)
    if f.root.has_error:
        return FileUnits(FileStatus.UNPARSED)
    s: set[int] = set()
    plus: set[int] = set()
    accepted: set[int] = set()
    for anchor in anchors:
        if isinstance(anchor, SpanAnchor):
            plus.update(range(anchor.start, anchor.end + 1))
            for ln in range(anchor.start, anchor.end + 1):
                for node in f.required(ln, ln):
                    f.add_node(s, node, accepted)
        elif isinstance(anchor, GapAnchor):
            k = anchor.gap_after
            if 1 <= k < f.n:
                for node in f.required(k, k + 1):
                    f.add_node(s, node, accepted)
    f.close(s, accepted)
    while True:
        bad = None
        for lo, hi in _runs(s | plus):
            bad = f.uncovered_byte(lo, hi, accepted)
            if bad is not None:
                break
        if bad is None:
            break
        node = f.root.named_descendant_for_byte_range(bad, bad + 1)
        before = (len(s), len(accepted))
        f.add_node(s, node if node is not None else f.root, accepted)
        if (len(s), len(accepted)) == before:  # cannot grow any other way: whole file
            s.update(range(1, f.n + 1))
            break
        f.close(s, accepted)
    return FileUnits(FileStatus.OK, tuple(Range(a, b, f.heading(a)) for a, b in _runs(s)))
