"""Use shingles to find similar texts, not as evidence that one can replace the other."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import zip_longest

from ..util import normalize_text, sha256_text

_MAX_NEAR_POOL = 300  # near-duplicate comparison is pairwise; beyond this only hash-based dedup applies
_EDITORIAL_FOOTER = re.compile(r"\n[ \t]*(?://|#)[ \t]*(?:reviewed|end of file|eof)[ \t]*\Z", re.I)


def normalized_content(text: str) -> str:
    """Keep punctuation: -1 and 1, or x < 3 and x > 3, are different values/constraints."""
    return " ".join(text.lower().split())


def _near_content(text: str) -> str:
    # Only these standalone editorial markers, not arbitrary comments (which can carry constraints).
    normalized = normalized_content(_EDITORIAL_FOOTER.sub("", text.rstrip()))
    return re.sub(r"(?<=[(\[{]) | (?=[)\]}])", "", normalized)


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
    """Coarse lookup key for existing memory DBs. Confirm equality with normalized_content before dropping."""
    return sha256_text(normalize_text(text))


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
    """Incremental duplicate detector. Feed items in priority order; the first occurrence wins."""

    def __init__(self, near_threshold: float = 0.88, similar_threshold: float = 0.5):
        self.near_threshold = near_threshold
        self.similar_threshold = min(similar_threshold, near_threshold)  # below this, items are simply distinct
        self._exact: dict[str, str] = {}
        self._norm: dict[str, str] = {}
        self._near: list[tuple[str, frozenset[str], str]] = []

    def check(self, item_id: str, text: str, content_hash: str | None = None) -> DupVerdict | None:
        """Classify `text` against everything added so far. Does NOT register it; call add() for kept items."""
        exact = content_hash or sha256_text(text)
        if (hit := self._exact.get(exact)) is not None:
            return DupVerdict("exact_duplicate", hit, 1.0)
        normalized = normalized_content(text)
        nh = sha256_text(normalized)
        if (hit := self._norm.get(nh)) is not None:
            return DupVerdict("normalized_duplicate", hit, 1.0)
        if not self._near:
            return None
        sh = shingles(text)
        layout = _near_content(text)
        best: tuple[float, str, str] | None = None
        for other_id, osh, other_layout in self._near:
            sim = jaccard(sh, osh)
            if sim < self.similar_threshold:
                continue
            if layout == other_layout:
                if sim >= self.near_threshold:
                    return DupVerdict("near_duplicate", other_id, round(sim, 3))
                continue
            if best is None or sim > best[0]:
                best = (sim, other_id, other_layout)
        if best is None:
            return None
        score, other_id, other = best
        a, b = next((a, b) for a, b in zip_longest(other.split(), layout.split()) if a != b)
        return DupVerdict("similar_but_different", other_id, round(score, 3),
                          [(a or "<end>")[:64], (b or "<end>")[:64]])

    def add(self, item_id: str, text: str, content_hash: str | None = None) -> None:
        self._exact.setdefault(content_hash or sha256_text(text), item_id)
        normalized = normalized_content(text)
        self._norm.setdefault(sha256_text(normalized), item_id)
        if len(self._near) < _MAX_NEAR_POOL:
            self._near.append((item_id, shingles(text), _near_content(text)))
