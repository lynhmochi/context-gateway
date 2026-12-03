"""Language-aware blanking of comments and string/char literals for the regex extractors.

`mask_source` returns text of identical length and line structure in which comment bodies and literal contents are
replaced by spaces (string delimiters are kept), so brace counting and start-of-line patterns cannot be fooled by
`{@code ...}` in a Javadoc, a raw string that spans lines, or a quote inside a char literal. It is a tokenizer-level
approximation (no regex-literal or template-expression handling), not a parser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
_NON_BREAK = re.compile(f"[^{_LINE_BREAKS}]")

_CHAR = re.compile(
    r"'(?:\\(?:u\{[0-9A-Fa-f_]+\}|u+[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2}|[0-7]{1,3}|[^\n\r])|[^'\\\n\r])'"
)
_SQ = re.compile(r"'(?:\\[\s\S]|[^'\\\n\r])*'")
_SQ_ML = re.compile(r"'(?:\\[\s\S]|[^'\\])*'")
_DQ = re.compile(r'"(?:\\[\s\S]|[^"\\\n\r])*"')
_DQ_ML = re.compile(r'"(?:\\[\s\S]|[^"\\])*"')
_TRIPLE_DQ = re.compile(r'"""(?:\\[\s\S]|[^\\])*?"""')
_TRIPLE_SQ = re.compile(r"'''(?:\\[\s\S]|[^\\])*?'''")
_VERBATIM = re.compile(r'"(?:[^"]|"")*"')
_BACKTICK = re.compile(r"`(?:\\[\s\S]|[^`\\])*`")
_GO_RAW = re.compile(r"`[^`]*`")
_DIRECTIVE_TAIL = re.compile(r"(?:\\\r?\n|[^\n])*")


@dataclass(frozen=True)
class _Spec:
    line_comment: tuple[str, ...] = ("//",)
    nested_block: bool = False
    dq: re.Pattern[str] = _DQ
    sq: re.Pattern[str] | None = _CHAR
    triple: tuple[str, ...] = ()
    backtick: re.Pattern[str] | None = None
    rust_raw: bool = False
    verbatim: bool = False
    directive: bool = False
    opener: re.Pattern[str] = field(init=False, compare=False, default=re.compile(""))

    def __post_init__(self) -> None:
        alts: list[str] = []
        if self.rust_raw:
            alts.append(r'(?<![\w$])b?r#*"')
        if self.verbatim:
            alts.append(r'\$?@"|@\$"')
        alts.extend(re.escape(t) for t in self.triple)
        alts.extend(re.escape(c) if c != "#" else r"#(?!\[)" for c in self.line_comment)
        alts.append(re.escape("/*"))
        if self.directive:
            alts.append(r"(?m:^[ \t]*#)")
        alts.append('"')
        if self.sq is not None:
            alts.append("'")
        if self.backtick is not None:
            alts.append("`")
        object.__setattr__(self, "opener", re.compile("|".join(alts)))


_JAVA = _Spec(triple=('"""',))
_SPECS: dict[str, _Spec] = {
    "java": _JAVA,
    "go": _Spec(backtick=_GO_RAW),
    "rust": _Spec(nested_block=True, dq=_DQ_ML, rust_raw=True),
    "csharp": _Spec(triple=('"""',), verbatim=True, directive=True),
    "kotlin": _Spec(nested_block=True, triple=('"""',)),
    "scala": _Spec(nested_block=True, triple=('"""',)),
    "swift": _Spec(nested_block=True, triple=('"""',), sq=None),
    "dart": _Spec(triple=('"""', "'''"), sq=_SQ),
    "c": _Spec(directive=True),
    "cpp": _Spec(directive=True),
    "php": _Spec(line_comment=("//", "#"), dq=_DQ_ML, sq=_SQ_ML),
    "javascript": _Spec(sq=_SQ, backtick=_BACKTICK),
    "typescript": _Spec(sq=_SQ, backtick=_BACKTICK),
}
MASKED_LANGUAGES = frozenset(_SPECS)
HEREDOC_ONLY_LANGUAGES = frozenset({"ruby"})


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    out: list[str] = []
    last = 0
    for a, b in spans:
        if a < last:
            continue
        out.append(text[last:a])
        out.append(_NON_BREAK.sub(" ", text[a:b]))
        last = b
    out.append(text[last:])
    return "".join(out)


def _find_block_end(text: str, i: int, nested: bool) -> int:
    n = len(text)
    depth = 1
    j = i + 2
    while j < n:
        close = text.find("*/", j)
        if close < 0:
            return n
        if nested:
            opened = text.find("/*", j, close)
            if opened >= 0:
                depth += 1
                j = opened + 2
                continue
        depth -= 1
        if depth == 0:
            return close + 2
        j = close + 2
    return n


_RUBY_HEREDOC = re.compile(r"<<([~-]?)(?:([\"'`])([A-Za-z_]\w*)\2|([A-Z_][A-Z0-9_]*))")


def _mask_ruby_heredocs(text: str) -> str:
    """Blank Ruby heredoc bodies only (code samples in specs would otherwise look like definitions).

    An opener is honoured only when its terminator line exists, so `a << B` or a stray `<<ID` never swallows
    the rest of the file. Comments, `%q` strings and regex literals are deliberately left alone.
    """
    lines = text.splitlines(keepends=True)
    if not any("<<" in ln for ln in lines):
        return text
    out = list(lines)
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if "<<" not in line or line.lstrip().startswith("#"):
            continue
        for m in _RUBY_HEREDOC.finditer(line):
            ident = m.group(3) or m.group(4)
            dashed = bool(m.group(1))
            end = None
            for j in range(i, len(lines)):
                body = lines[j].rstrip("\r\n")
                if (body.strip() if dashed else body) == ident:
                    end = j
                    break
            if end is None:
                continue
            for j in range(i, end):
                out[j] = _NON_BREAK.sub(" ", out[j])
            i = end + 1
    return "".join(out)


def mask_source(text: str, language: str) -> str:
    """Blank comments and literal contents; unknown languages are returned unchanged."""
    if language == "ruby":
        return _mask_ruby_heredocs(text)
    spec = _SPECS.get(language)
    if spec is None:
        return text
    spans: list[tuple[int, int]] = []
    search = spec.opener.search
    pos = 0
    while True:
        m = search(text, pos)
        if m is None:
            break
        tok = m.group(0)
        start = m.start()
        pos = m.end()
        if tok.startswith("/*"):
            end = _find_block_end(text, start, spec.nested_block)
            spans.append((start, end))
            pos = end
        elif tok in spec.line_comment or (tok == "#" and "#" in spec.line_comment):
            end = text.find("\n", pos)
            end = len(text) if end < 0 else end
            spans.append((start, end))
            pos = end
        elif spec.directive and tok.strip() == "#":
            end = _DIRECTIVE_TAIL.match(text, pos).end()  # type: ignore[union-attr]
            spans.append((start, end))
            pos = end
        elif tok in spec.triple:
            rx = _TRIPLE_DQ if tok == '"""' else _TRIPLE_SQ
            lit = rx.match(text, start)
            if lit:
                spans.append((start + 3, lit.end() - 3))
                pos = lit.end()
        elif tok.startswith(("r", "br")) and spec.rust_raw and tok.endswith('"'):
            hashes = tok.count("#")
            close = text.find('"' + "#" * hashes, pos)
            end = len(text) if close < 0 else close + 1 + hashes
            spans.append((pos, max(pos, end - 1 - hashes)))
            pos = end
        elif spec.verbatim and tok in ('@"', '$@"', '@$"'):
            lit = _VERBATIM.match(text, m.end() - 1)
            if lit:
                spans.append((m.end(), lit.end() - 1))
                pos = lit.end()
        elif tok == '"':
            lit = spec.dq.match(text, start)
            if lit:
                spans.append((start + 1, lit.end() - 1))
                pos = lit.end()
        elif tok == "'" and spec.sq is not None:
            lit = spec.sq.match(text, start)
            if lit:
                spans.append((start + 1, lit.end() - 1))
                pos = lit.end()
        elif tok == "`" and spec.backtick is not None:
            lit = spec.backtick.match(text, start)
            if lit:
                spans.append((start + 1, lit.end() - 1))
                pos = lit.end()
    return _blank(text, spans) if spans else text
