"""Structure-aware member scan for Java: methods and constructors, including multi-line signatures, bodiless
interface/abstract methods and methods of anonymous classes.

It runs on comment/literal-masked source (see lexmask) and tracks a context stack of `{}` blocks instead of matching
single lines, so a signature spread over several lines, a field initializer, a lambda or an `if` block cannot be mistaken
for a member. Types are only needed here to qualify member names; the regex extractor reports the type symbols itself.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

_EVENT = re.compile(r"[{}();]")
_ANNOTATION = re.compile(r"@(?!interface\b)[A-Za-z_$][\w$.]*(?:\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))?")
_TYPE_DECL = re.compile(
    r"^\s*(?:(?:public|private|protected|static|final|abstract|strictfp|sealed|non-sealed)\s+)*"
    r"(?:@\s*interface|class|interface|enum|record)\s+(?P<name>[A-Za-z_$][\w$]*)"
)
_NEW_CALL = re.compile(r"\bnew\s+[\w$.]+(?:\s*<[^()]*>)?\s*\(")
_NOT_MEMBER_PREFIX = re.compile(r"[=(){}]|->|\b(?:new|return|throw|else|if|for|while|switch|catch|try|do|assert|case)\b")
_TAIL = re.compile(r"^\s*(?:\[\s*\]\s*)*(?:throws\s+[\w$.,<>?\s]+)?\s*(?:default\b.*)?$", re.S)
_NOT_NAMES = frozenset({"if", "for", "while", "switch", "catch", "synchronized", "return", "new", "else", "do", "try"})


@dataclass
class JavaMember:
    name: str
    qualified_name: str
    parent: str | None
    start_line: int
    end_line: int


class _Ctx:
    __slots__ = ("kind", "tq", "consts", "saved_parens", "in_parens", "header_start", "member", "keep_header")

    def __init__(self, kind: str, tq: str | None, saved_parens: int = 0, in_parens: bool = False,
                 header_start: int = 0, member: JavaMember | None = None, consts: bool = False,
                 keep_header: bool = False) -> None:
        self.kind = kind
        self.tq = tq
        self.consts = consts
        self.saved_parens = saved_parens
        self.in_parens = in_parens
        self.header_start = header_start
        self.member = member
        self.keep_header = keep_header


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _is_anonymous_class(header: str) -> bool:
    end = len(header.rstrip()) - 1
    return any(_matching_paren(header, m.end() - 1) == end for m in _NEW_CALL.finditer(header))


def _member_name(header: str) -> tuple[str, int] | None:
    """(name, offset in header) when `header` is a method/constructor declaration, else None."""
    p = header.find("(")
    if p <= 0:
        return None
    m = re.search(r"([A-Za-z_$][\w$]*)\s*$", header[:p])
    if m is None or m.group(1) in _NOT_NAMES or _NOT_MEMBER_PREFIX.search(header[: m.start()]):
        return None
    q = _matching_paren(header, p)
    if q < 0 or not _TAIL.match(header[q + 1 :]):
        return None
    return m.group(1), m.start(1)


def scan_java_members(masked_lines: list[str]) -> list[JavaMember]:
    text = "\n".join(masked_lines)
    starts = [0]
    for line in masked_lines:
        starts.append(starts[-1] + len(line) + 1)

    def line_of(offset: int) -> int:
        return bisect_right(starts, offset)

    members: list[JavaMember] = []
    stack = [_Ctx("root", None)]
    parens = 0
    hstart = 0

    def blank_annotations(raw: str) -> str:
        return _ANNOTATION.sub(lambda m: " " * len(m.group()), raw)

    def record(header: str, base: int, end_offset: int | None) -> JavaMember | None:
        top = stack[-1]
        found = _member_name(header)
        if found is None or top.tq is None:
            return None
        name, rel = found
        start = line_of(base + rel)
        member = JavaMember(name, f"{top.tq}.{name}", top.tq, start, start if end_offset is None else line_of(end_offset))
        members.append(member)
        return member

    for m in _EVENT.finditer(text):
        ch = m.group()
        pos = m.start()
        top = stack[-1]
        if ch == "(":
            parens += 1
        elif ch == ")":
            parens = max(0, parens - 1)
        elif ch == ";":
            if parens == 0:
                if top.kind == "type":
                    if top.consts:
                        top.consts = False
                    else:
                        record(blank_annotations(text[hstart:pos]), hstart, pos)
                hstart = pos + 1
        elif ch == "{":
            header = blank_annotations(text[hstart:pos])
            decl = _TYPE_DECL.match(header) if parens == 0 else None
            member: JavaMember | None = None
            if decl is not None:
                tq = f"{top.tq}.{decl.group('name')}" if top.tq else decl.group("name")
                ctx = _Ctx("type", tq, consts=decl.group(0).lstrip().split()[-2] == "enum")
            elif top.kind == "type" and parens == 0 and not top.consts and not _is_anonymous_class(header):
                member = record(header, hstart, None)
                ctx = _Ctx("body", top.tq, member=member)
            elif top.kind == "type" and parens == 0 and top.consts and header.strip():
                ctx = _Ctx("type", top.tq)
            elif top.tq and _is_anonymous_class(header):
                ctx = _Ctx("type", f"{top.tq}.<anonymous>", keep_header=True)
            else:
                ctx = _Ctx("body", top.tq)
            ctx.saved_parens = parens
            ctx.in_parens = parens > 0
            ctx.header_start = hstart
            stack.append(ctx)
            parens = 0
            hstart = pos + 1
        else:
            if len(stack) > 1:
                ctx = stack.pop()
                if ctx.member is not None:
                    ctx.member.end_line = line_of(pos)
                parens = ctx.saved_parens
                hstart = ctx.header_start if ctx.in_parens or ctx.keep_header else pos + 1
            else:
                hstart = pos + 1
    return members
