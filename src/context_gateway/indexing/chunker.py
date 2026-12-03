"""Symbol-aware chunking: prefers cutting at symbol/heading boundaries, falls back to size limits."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..code.symbols import SymbolDraft
from ..util import split_identifier

_CHUNKABLE_KINDS = {"class", "function", "method", "interface", "struct", "enum", "trait", "impl", "module",
                    "type", "namespace", "heading"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


@dataclass
class ChunkDraft:
    ordinal: int
    start_line: int  # 1-based inclusive
    end_line: int
    content: str
    symbols: str  # space-separated qualified names starting in this chunk
    kind: str = "code"


def build_terms(content: str, symbol_names: str) -> str:
    """Extra FTS tokens: identifier parts (camelCase/snake_case) that the unicode61 tokenizer would not split."""
    terms: set[str] = set()
    for m in _IDENT.finditer(content):
        tok = m.group(0)
        if "_" in tok or any(c.isupper() for c in tok[1:]):
            terms.update(split_identifier(tok))
    for name in symbol_names.split():
        terms.update(split_identifier(name.replace(".", "_")))
    return " ".join(sorted(t for t in terms if len(t) > 1))


def chunk_text(
    text: str,
    symbols: list[SymbolDraft],
    *,
    max_chars: int = 2400,
    min_chars: int = 500,
    kind: str = "code",
) -> list[ChunkDraft]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return []
    boundaries = {s.start_line - 1 for s in symbols if s.kind in _CHUNKABLE_KINDS and s.qualified_name.count(".") <= 1}
    starts_at: dict[int, list[str]] = {}
    for s in symbols:
        starts_at.setdefault(s.start_line - 1, []).append(s.qualified_name)

    raw: list[tuple[int, int, str | None]] = []  # (start_idx, end_idx, forced_content)
    cur_start, cur_chars = 0, 0
    for i, line in enumerate(lines):
        ll = len(line) + 1
        if ll > max_chars:  # pathological single line (minified, data blob): hard-split by characters
            if i > cur_start:
                raw.append((cur_start, i - 1, None))
            for off in range(0, len(line), max_chars):
                raw.append((i, i, line[off : off + max_chars]))
            cur_start, cur_chars = i + 1, 0
            continue
        if i > cur_start and ((i in boundaries and cur_chars >= min_chars) or cur_chars + ll > max_chars):
            raw.append((cur_start, i - 1, None))
            cur_start, cur_chars = i, 0
        cur_chars += ll
    if cur_start < len(lines):
        raw.append((cur_start, len(lines) - 1, None))

    out: list[ChunkDraft] = []
    for s, e, forced in raw:
        if forced is not None:
            content, a, b = forced, s, e
        else:
            while s < e and not lines[s].strip():
                s += 1
            while e > s and not lines[e].strip():
                e -= 1
            content, a, b = "\n".join(lines[s : e + 1]), s, e
        if not content.strip():
            continue
        names: list[str] = []
        for ln in range(a, b + 1):
            names.extend(starts_at.get(ln, []))
        out.append(ChunkDraft(len(out), a + 1, b + 1, content, " ".join(dict.fromkeys(names)), kind))
    return out
