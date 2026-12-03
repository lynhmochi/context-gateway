"""Dependency-free default embedder: signed feature hashing of word, bigram and char-trigram features.

HONEST LIMITS: this is *approximate lexical-semantic* matching (shared stems, morphology, identifier parts and
word pairs). It has no knowledge of synonyms ("sign in" vs "login"). Use the sentence-transformers or
OpenAI-compatible providers for real semantic similarity.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Literal

from ..util import content_words, stem
from .base import EmbeddingProvider, ProviderStatus, l2_normalize


class HashingEmbedder(EmbeddingProvider):
    name = "hashing"
    min_score = 0.15
    full_score = 0.55

    def __init__(self, dim: int = 512):
        self.dim = dim

    @property
    def model_key(self) -> str:
        return f"hashing-v1-{self.dim}"

    def check(self) -> ProviderStatus:
        return ProviderStatus(True)

    def _add(self, vec: list[float], feature: str, weight: float) -> None:
        raw = feature.encode("utf-8", errors="replace")
        h = zlib.crc32(raw)
        sign = 1.0 if zlib.adler32(raw) & 1 else -1.0
        vec[h % self.dim] += sign * weight

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = [stem(t) for t in content_words(text)]
        if not toks:
            return vec
        for tok, c in Counter(toks).items():
            w = 1.0 + math.log(c)
            self._add(vec, tok, w)
            if len(tok) >= 5:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    self._add(vec, "#" + padded[i : i + 3], 0.25 * w)
        for a, b in zip(toks, toks[1:]):
            self._add(vec, f"{a} {b}", 0.5)
        return l2_normalize(vec)

    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    @staticmethod
    def _features(text: str) -> tuple[set[str], set[str]]:
        stems = {stem(t) for t in content_words(text)}
        grams = {f"{s[i:i + 3]}" for s in stems if len(s) >= 5 for i in range(len(s) - 2)}
        return stems, grams

    def shares_features(self, query: str, text: str) -> bool:
        """A genuine hashing match shares a stem or at least two character trigrams with the query. This removes
        hits that exist only because two unrelated features landed in the same hash bucket."""
        q_stems, q_grams = self._features(query)
        t_stems, t_grams = self._features(text)
        return bool(q_stems & t_stems) or len(q_grams & t_grams) >= 3
