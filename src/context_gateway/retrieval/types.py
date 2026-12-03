"""Shared retrieval types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..storage.scope import ProjectScope


@dataclass
class Filters:
    path_prefix: str | None = None
    languages: list[str] | None = None
    kinds: set[str] | None = None  # code | doc | config | memory
    changed_paths: set[str] | None = None  # restrict to these files (git-changed)
    modified_after: float | None = None
    # memory-side filters
    levels: list[int] | None = None
    tags: list[str] | None = None
    memory_kinds: list[str] | None = None
    epistemic: list[str] | None = None
    include_archived: bool = False

    def key(self) -> tuple[Any, ...]:
        return (
            self.path_prefix,
            tuple(self.languages or ()),
            tuple(sorted(self.kinds or ())),
            tuple(sorted(self.changed_paths or ())),
            self.modified_after,
            tuple(self.levels or ()),
            tuple(self.tags or ()),
            tuple(self.memory_kinds or ()),
            tuple(self.epistemic or ()),
            self.include_archived,
        )

    @property
    def has_chunk_filters(self) -> bool:
        return bool(self.path_prefix or self.languages or self.changed_paths is not None or self.modified_after)


@dataclass
class Candidate:
    item_id: str
    kind: str  # code | doc | config | memory
    source_id: str  # file:<path> or memory id
    content: str
    token_count: int
    content_hash: str
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbols: str = ""
    title: str | None = None
    language: str | None = None
    last_modified: float | None = None
    # raw signals
    lexical: float = 0.0  # positive bm25
    semantic: float = 0.0  # cosine
    # scored
    lex_norm: float = 0.0
    sem_norm: float = 0.0
    recency: float = 0.0
    meta: float = 0.0
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # memory fields: level, epistemic_status, importance, ...

    @property
    def location(self) -> str:
        if self.extra.get("location"):
            return str(self.extra["location"])
        if self.path:
            if self.start_line is not None:
                return f"{self.path}:{self.start_line}-{self.end_line}"
            return self.path
        return self.source_id


class CandidateSource(Protocol):
    """A corpus the retrieval engine can query (code/doc chunks, memories, ...)."""

    name: str

    def handles(self, filters: Filters) -> bool: ...

    def lexical(self, scope: ProjectScope, fts_query: str, filters: Filters, limit: int) -> list[Candidate]: ...

    def semantic(
        self, scope: ProjectScope, qvec: list[float], filters: Filters, limit: int, min_score: float
    ) -> list[Candidate]: ...


@dataclass
class SearchResponse:
    items: list[Candidate]
    mode: str  # hybrid | lexical | semantic | none
    warnings: list[str] = field(default_factory=list)
    candidates_considered: int = 0
    cache_hit: bool = False
    latency_ms: float = 0.0
    query_terms: list[str] = field(default_factory=list)
    confidence: str = "none"  # high | medium | low | none
    notes: list[str] = field(default_factory=list)
