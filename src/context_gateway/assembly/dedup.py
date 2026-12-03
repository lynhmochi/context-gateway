"""Drop a copy only when equivalence is certain; similarity alone just flags a pair for the caller to review."""

from __future__ import annotations

import hashlib
import io
import tokenize
from dataclasses import dataclass, field
from itertools import zip_longest

from ..util import normalize_text, sha256_text
from .bracekey import brace_token_key
from .layout import layout_key

_MAX_NEAR_POOL = 300  # similarity comparison is pairwise; beyond this only certain-equivalence dedup applies
# f-strings (3.12+) hide spacing that changes output, e.g. f"{x = }" vs f"{x=}"; any other token type is unknown.
_SAFE_PY_TOKENS = frozenset({tokenize.NAME, tokenize.NUMBER, tokenize.STRING, tokenize.OP, tokenize.COMMENT,
                             tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER})


def token_key(text: str, language: str | None) -> str | None:
    """Layout-insensitive token digest for the languages with a lexer here (Python, brace languages)."""
    if language == "python":
        return python_token_key(text)
    return brace_token_key(text, language)


def python_token_key(text: str) -> str | None:
    """Digest of the Python token stream, or None when equivalence cannot be established.

    Ignores only spacing between tokens, trailing whitespace, blank lines and line joins. Comments, literals and
    indentation must match exactly. Fragments that do not tokenize (or contain f-strings) are treated as unknown.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(layout_key(text) + "\n").readline))
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None
    h = hashlib.sha256()
    for t in tokens:
        if t.type not in _SAFE_PY_TOKENS:
            return None
        if t.type == tokenize.NL:
            continue
        value = t.string.rstrip() if t.type == tokenize.COMMENT else ("" if t.type in (tokenize.NEWLINE, tokenize.DEDENT) else t.string)
        h.update(f"{t.type}:{len(value)}:{value}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()


def shingles(text: str, k: int = 3) -> frozenset[str]:
    toks = normalize_text(text).split()
    if len(toks) < k:
        return frozenset(toks)
    return frozenset(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def normalized_hash(text: str) -> str:
    """Coarse lookup key kept for existing memory DBs. Confirm with layout_key equality before treating as a copy."""
    return sha256_text(normalize_text(text))


def _first_difference(a: str, b: str) -> list[str]:
    pair = next(((x, y) for x, y in zip_longest(a.split(), b.split()) if x != y), None)
    if pair is None:  # same words; spacing, indentation or line breaks differ
        pair = next(((repr(x) if x is not None else None, repr(y) if y is not None else None)
                     for x, y in zip_longest(a.split("\n"), b.split("\n")) if x != y), ("", ""))
    return [(pair[0] or "<end>")[:64], (pair[1] or "<end>")[:64]]


@dataclass
class DupVerdict:
    kind: str  # exact_duplicate | normalized_duplicate | near_duplicate | similar_but_different
    of: str
    similarity: float
    differs_in: list[str] = field(default_factory=list)

    @property
    def drop(self) -> bool:
        return self.kind != "similar_but_different"


class DupIndex:
    """Incremental duplicate detector. Feed items in priority order; the first occurrence wins.

    Drops: exact bytes; same text apart from line endings/outer whitespace; for Python and the brace languages in
    bracekey.BRACE_DEDUP_LANGUAGES, the same token stream (spacing/blank lines/brace-language indentation differ).
    Everything else that merely looks similar is kept and reported as similar_but_different.
    """

    def __init__(self, similar_threshold: float = 0.5):
        self.similar_threshold = similar_threshold
        self._exact: dict[str, str] = {}
        self._layout: dict[str, str] = {}
        self._tokens: dict[str, str] = {}  # python and brace-language digests already include the language
        self._near: list[tuple[str, frozenset[str], str]] = []

    def check(self, item_id: str, text: str, content_hash: str | None = None, language: str | None = None) -> DupVerdict | None:
        """Classify `text` against everything added so far. Does NOT register it; call add() for kept items."""
        if (hit := self._exact.get(content_hash or sha256_text(text))) is not None:
            return DupVerdict("exact_duplicate", hit, 1.0)
        layout = layout_key(text)
        if (hit := self._layout.get(sha256_text(layout))) is not None:
            return DupVerdict("normalized_duplicate", hit, 1.0)
        if self._tokens and (key := token_key(text, language)) is not None:
            if (hit := self._tokens.get(key)) is not None:
                return DupVerdict("near_duplicate", hit, 1.0)
        if not self._near:
            return None
        sh = shingles(text)
        best: tuple[float, str, str] | None = None
        for other_id, osh, other_layout in self._near:
            sim = jaccard(sh, osh)
            if sim >= self.similar_threshold and (best is None or sim > best[0]):
                best = (sim, other_id, other_layout)
        if best is None:
            return None
        score, other_id, other = best
        return DupVerdict("similar_but_different", other_id, round(score, 3), _first_difference(other, layout))

    def add(self, item_id: str, text: str, content_hash: str | None = None, language: str | None = None) -> None:
        self._exact.setdefault(content_hash or sha256_text(text), item_id)
        layout = layout_key(text)
        self._layout.setdefault(sha256_text(layout), item_id)
        if (key := token_key(text, language)) is not None:
            self._tokens.setdefault(key, item_id)
        if len(self._near) < _MAX_NEAR_POOL:
            self._near.append((item_id, shingles(text), layout))
