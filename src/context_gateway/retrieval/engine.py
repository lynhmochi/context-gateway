"""Hybrid retrieval engine: lexical (FTS5/bm25) + semantic (vectors) + recency + metadata, with a light
heuristic rerank and an LRU query cache. Degrades to lexical-only (with an explicit warning) when no embedding
provider is available."""

from __future__ import annotations

import dataclasses
import re
import time
from collections import OrderedDict
from threading import Lock

from ..config import Settings
from ..embeddings.service import EmbeddingService
from ..errors import InvalidInput
from ..storage.scope import ProjectScope
from ..util import clamp, now, stem, words
from .chunk_source import ChunkSource
from .lexical import build_fts_query, identifier_parts
from .types import Candidate, CandidateSource, Filters, SearchResponse

_MAX_QUERY_CHARS = 2000
_MIN_FINAL_SCORE = 0.10
_RAW_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
VALID_MODES = ("hybrid", "lexical", "semantic")


def _age_text(ts: float | None) -> str | None:
    if not ts:
        return None
    days = (now() - ts) / 86400
    if days < 1:
        return "modified today"
    return f"modified {int(days)}d ago"


class RetrievalEngine:
    def __init__(self, settings: Settings, embeddings: EmbeddingService):
        self.settings = settings
        self.embeddings = embeddings
        self.sources: list[CandidateSource] = [ChunkSource(embeddings)]
        self._cache: OrderedDict[tuple, SearchResponse] = OrderedDict()
        self._cache_lock = Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    def add_source(self, source: CandidateSource) -> None:
        self.sources.append(source)

    # ------------------------------------------------------------------ cache
    def _cache_get(self, key: tuple) -> SearchResponse | None:
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
            return hit

    def _cache_put(self, key: tuple, resp: SearchResponse) -> None:
        cap = self.settings.retrieval.query_cache_size
        if cap <= 0:
            return
        with self._cache_lock:
            self._cache[key] = resp
            self._cache.move_to_end(key)
            while len(self._cache) > cap:
                self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    @staticmethod
    def _copy(resp: SearchResponse, **over) -> SearchResponse:
        items = [dataclasses.replace(c, reasons=list(c.reasons), extra=dict(c.extra)) for c in resp.items]
        return dataclasses.replace(resp, items=items, warnings=list(resp.warnings), notes=list(resp.notes), **over)

    # ------------------------------------------------------------------ search
    def search(
        self,
        scope: ProjectScope,
        query: str,
        *,
        limit: int | None = None,
        filters: Filters | None = None,
        mode: str = "hybrid",
        weights: dict[str, float] | None = None,
    ) -> SearchResponse:
        """`weights` optionally overrides weight_lexical/semantic/recency/metadata for this call (profile tuning)."""
        t0 = time.perf_counter()
        cfg = self.settings.retrieval
        if not isinstance(query, str) or not query.strip():
            raise InvalidInput("query must be a non-empty string")
        if mode not in VALID_MODES:
            raise InvalidInput(f"mode must be one of {', '.join(VALID_MODES)}")
        query = query.strip()[:_MAX_QUERY_CHARS]
        limit = max(1, min(limit or cfg.default_limit, cfg.max_limit))
        filters = filters or Filters()
        avail, _ = self.embeddings.availability()
        wkey = tuple(sorted((weights or {}).items()))
        key = (scope.project_id, scope.data_version(), query, limit, mode, filters.key(), self.embeddings.model_key, avail, wkey)
        cached = self._cache_get(key)
        if cached is not None:
            self.cache_hits += 1
            return self._copy(cached, cache_hit=True, latency_ms=(time.perf_counter() - t0) * 1000)
        self.cache_misses += 1
        resp = self._search_uncached(scope, query, limit, filters, mode, weights)
        resp.latency_ms = (time.perf_counter() - t0) * 1000
        self._cache_put(key, self._copy(resp))
        return resp

    def _search_uncached(
        self, scope: ProjectScope, query: str, limit: int, filters: Filters, mode: str, weights: dict[str, float] | None = None
    ) -> SearchResponse:
        cfg = self.settings.retrieval
        fts_query, terms = build_fts_query(query)
        pool = max(limit * cfg.candidate_multiplier, 20)
        warnings: list[str] = []
        active = [s for s in self.sources if s.handles(filters)]

        merged: dict[str, Candidate] = {}

        def merge(c: Candidate) -> None:
            cur = merged.get(c.item_id)
            if cur is None:
                merged[c.item_id] = c
            else:
                cur.lexical = max(cur.lexical, c.lexical)
                cur.semantic = max(cur.semantic, c.semantic)

        if mode in ("hybrid", "lexical") and fts_query:
            for src in active:
                for c in src.lexical(scope, fts_query, filters, pool):
                    merge(c)

        qvec = None
        sem_used = False
        if mode in ("hybrid", "semantic"):
            qvec, warn = self.embeddings.embed_query(query)
            if warn:
                warnings.append(warn)
                if mode == "semantic" and fts_query:
                    warnings.append("requested semantic mode; fell back to lexical retrieval")
                    for src in active:
                        for c in src.lexical(scope, fts_query, filters, pool):
                            merge(c)
            else:
                assert qvec is not None
                sem_used = True
                for src in active:
                    for c in src.semantic(scope, qvec, filters, pool, self.embeddings.provider.min_score):
                        merge(c)

        cands = list(merged.values())
        if sem_used:
            prov = self.embeddings.provider
            cands = [c for c in cands if c.lexical > 0 or prov.shares_features(query, c.content)]
        considered = len(cands)
        effective = "none"
        if cands:
            lex_present = any(c.lexical > 0 for c in cands)
            effective = "hybrid" if (sem_used and lex_present) else "semantic" if sem_used else "lexical"
            if sem_used and not lex_present:
                effective = "semantic"
            self._score(cands, terms, query, sem_used, weights)
            cands = [c for c in cands if c.score >= _MIN_FINAL_SCORE]
            cands.sort(key=lambda c: (-c.score, c.path or "", c.start_line or 0))
        items = cands[:limit]
        confidence = "none"
        if items:
            top = items[0].score
            confidence = "high" if top >= 0.65 else "medium" if top >= 0.40 else "low"
        notes = []
        if not items:
            notes.append("no relevant results; try different keywords, a symbol name, or re-index the project")
        return SearchResponse(
            items=items,
            mode=effective if items else ("lexical" if not sem_used else "hybrid"),
            warnings=warnings,
            candidates_considered=considered,
            query_terms=terms,
            confidence=confidence,
            notes=notes,
        )

    # ------------------------------------------------------------------ scoring
    def _score(
        self, cands: list[Candidate], terms: list[str], query: str, sem_used: bool, weights: dict[str, float] | None = None
    ) -> None:
        cfg = self.settings.retrieval
        prov = self.embeddings.provider
        w = weights or {}
        w_lex = w.get("weight_lexical", cfg.weight_lexical)
        w_sem = w.get("weight_semantic", cfg.weight_semantic)
        w_rec = w.get("weight_recency", cfg.weight_recency)
        w_meta = w.get("weight_metadata", cfg.weight_metadata)
        if not sem_used:  # provider unavailable: lexical takes over the semantic share
            w_lex, w_sem = w_lex + w_sem, 0.0
        max_lex = max((c.lexical for c in cands), default=0.0) or 1.0
        span = max(prov.full_score - prov.min_score, 1e-6)
        stems = {stem(t) for t in terms}
        raw_idents = {m.group(0).lower() for m in _RAW_IDENT.finditer(query) if len(m.group(0)) > 2}
        qnorm = " ".join(words(query))
        half = max(cfg.recency_half_life_days, 0.1)
        for c in cands:
            c.lex_norm = c.lexical / max_lex if c.lexical > 0 else 0.0
            c.sem_norm = clamp((c.semantic - prov.min_score) / span) if c.semantic > 0 else 0.0
            ts = c.last_modified
            half_c = float(c.extra.get("_half_life_days") or half)
            c.recency = 0.5 ** (max(0.0, now() - ts) / 86400 / half_c) if ts else 0.5

            hay_words = {stem(w) for w in words(c.content)} if terms else set()
            path_words = {stem(w) for w in words((c.path or c.title or "").replace("/", " ").replace(".", " "))}
            sym_names = [s.split(".")[-1] for s in c.symbols.split()]
            sym_words = {stem(p) for n in sym_names for p in identifier_parts(n)}
            coverage = len(stems & (hay_words | sym_words | path_words)) / len(stems) if stems else 0.0
            path_hit = bool(stems & path_words)
            sym_hit = bool(stems & sym_words)
            sym_exact = any(n.lower() in raw_idents for n in sym_names)
            c.meta = clamp(0.5 * path_hit + 0.5 * sym_hit + 0.5 * sym_exact)
            phrase = len(terms) >= 2 and " ".join(terms[:4]) in " ".join(words(c.content))
            lex_part = c.lex_norm * (0.5 + 0.5 * coverage)
            base = w_lex * lex_part + w_sem * c.sem_norm + w_rec * c.recency * (1.0 if (c.lex_norm or c.sem_norm) else 0.0) + w_meta * c.meta
            if cfg.rerank:
                base += 0.08 * phrase + 0.12 * sym_exact
            c.score = clamp(base)

            reasons: list[str] = []
            if c.lexical > 0:
                hit = sorted(t for t in terms if stem(t) in (hay_words | sym_words | path_words))[:6]
                reasons.append(f"keyword match ({', '.join(hit)})" if hit else "keyword match")
            if sym_exact:
                reasons.append("exact symbol name match")
            elif sym_hit:
                reasons.append("symbol name matches query terms")
            if path_hit:
                reasons.append("path matches query terms")
            if phrase:
                reasons.append("phrase match")
            if c.semantic > 0 and c.sem_norm > 0:
                reasons.append(f"semantic similarity {c.semantic:.2f} ({prov.name})")
            age = _age_text(c.last_modified)
            if age and c.recency > 0.8:
                reasons.append(age)
            if c.kind == "memory":
                q = float(c.extra.get("_quality", 1.0))
                c.score = clamp(c.score * q)
                label = f"L{c.extra.get('level', '?')} {c.extra.get('memory_kind', 'memory')} memory ({c.extra.get('epistemic_status', '?')})"
                if c.extra.get("status", "active") != "active":
                    label += f", {c.extra['status']}"
                reasons.append(label)
                if c.extra.get("stale"):
                    reasons.append("stale: not updated or verified for a long time; confirm before relying on it")
            c.reasons = reasons or ["weak match"]
