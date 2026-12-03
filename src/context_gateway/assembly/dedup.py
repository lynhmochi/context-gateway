"""Deduplication: exact, normalized-hash and near-duplicate detection.

Near-duplicates are only collapsed when their *critical signature* (numbers, versions, negations/modals such as
not/never/must/only) is identical: two near-identical paragraphs that disagree about a limit or a prohibition are
different information and are both kept (flagged as similar), never merged because they look alike."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..util import normalize_text, sha256_text

_SIG_WORDS = frozenset(
    """not no never cannot without must shall only always forbidden prohibited disallow disallowed deprecated
    required mandatory dont doesnt isnt wont mustnt avoid ban banned""".split()
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[a-z']+")
_MAX_NEAR_POOL = 300  # near-duplicate comparison is pairwise; beyond this only hash-based dedup applies


def critical_signature(text: str) -> frozenset[str]:
    low = text.lower().replace("n't", "nt")
    sig = {w for w in _WORD.findall(low) if w in _SIG_WORDS}
    sig.update(_NUMBER.findall(low))
    return frozenset(sig)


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
        self._near: list[tuple[str, frozenset[str], frozenset[str]]] = []

    def check(self, item_id: str, text: str, content_hash: str | None = None) -> DupVerdict | None:
        """Classify `text` against everything added so far. Does NOT register it; call add() for kept items."""
        exact = content_hash or sha256_text(text)
        if (hit := self._exact.get(exact)) is not None:
            return DupVerdict("exact_duplicate", hit, 1.0)
        nh = normalized_hash(text)
        if (hit := self._norm.get(nh)) is not None:
            return DupVerdict("normalized_duplicate", hit, 1.0)
        if not self._near:
            return None
        sh = shingles(text)
        sig = critical_signature(text)
        best: DupVerdict | None = None
        for other_id, osh, osig in self._near:
            sim = jaccard(sh, osh)
            if sim < self.similar_threshold:
                continue
            if sig == osig:
                if sim >= self.near_threshold:
                    return DupVerdict("near_duplicate", other_id, round(sim, 3))
                continue
            if best is None or sim > best.similarity:
                diff = sorted(sig.symmetric_difference(osig))[:6]
                best = DupVerdict("similar_but_different", other_id, round(sim, 3), diff)
        return best

    def add(self, item_id: str, text: str, content_hash: str | None = None) -> None:
        self._exact.setdefault(content_hash or sha256_text(text), item_id)
        self._norm.setdefault(normalized_hash(text), item_id)
        if len(self._near) < _MAX_NEAR_POOL:
            self._near.append((item_id, shingles(text), critical_signature(text)))
