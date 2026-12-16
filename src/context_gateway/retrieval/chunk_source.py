"""Chunk corpus (code, docs, config) for the retrieval engine: FTS5 lexical + vector semantic candidates."""

from __future__ import annotations

import sqlite3
from typing import Any

from ..embeddings.service import EmbeddingService
from ..storage.scope import ProjectScope
from .types import Candidate, Filters

_COLS = (
    "c.id AS cid, c.ref, c.kind, c.content, c.symbols, c.content_hash, c.token_count, c.start_line, c.end_line, "
    "s.path, s.language, s.modified_at"
)
_FROM = "chunks c JOIN sources s ON s.id = c.source_id AND s.project_id = c.project_id"


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _filter_sql(f: Filters) -> tuple[str, dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if f.path_prefix:
        prefix = f.path_prefix.replace("\\", "/").lstrip("./").rstrip("/")
        clauses.append("(s.path = :fp_exact OR s.path LIKE :fp_like ESCAPE '\\')")
        params["fp_exact"] = prefix
        params["fp_like"] = _like_escape(prefix) + "/%"
    if f.languages:
        names = [f"fl{i}" for i in range(len(f.languages))]
        clauses.append(f"s.language IN ({','.join(':' + n for n in names)})")
        params.update({n: v.lower() for n, v in zip(names, f.languages)})
    if f.kinds:
        wanted = [k for k in f.kinds if k in ("code", "doc", "config")]
        if wanted:
            names = [f"fk{i}" for i in range(len(wanted))]
            clauses.append(f"c.kind IN ({','.join(':' + n for n in names)})")
            params.update(dict(zip(names, wanted)))
    if f.changed_paths is not None:
        paths = sorted(f.changed_paths)
        if not paths:
            clauses.append("0")
        else:
            names = [f"fc{i}" for i in range(len(paths))]
            clauses.append(f"s.path IN ({','.join(':' + n for n in names)})")
            params.update(dict(zip(names, paths)))
    if f.modified_after:
        clauses.append("s.modified_at >= :fmod")
        params["fmod"] = f.modified_after
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def row_to_candidate(r: sqlite3.Row) -> Candidate:
    return Candidate(
        item_id=r["ref"],
        kind=r["kind"],
        source_id=f"file:{r['path']}",
        content=r["content"],
        token_count=int(r["token_count"]),
        content_hash=r["content_hash"],
        path=r["path"],
        start_line=int(r["start_line"]),
        end_line=int(r["end_line"]),
        symbols=r["symbols"] or "",
        language=r["language"],
        last_modified=r["modified_at"],
    )


class ChunkSource:
    name = "chunks"

    def __init__(self, embeddings: EmbeddingService):
        self.embeddings = embeddings

    @staticmethod
    def load(scope: ProjectScope, refs: list[str]) -> list[Candidate]:
        """Fetch chunks by item id (explicit request: score 1.0). Unknown ids are simply absent from the result."""
        if not refs:
            return []
        marks = ",".join(f":r{i}" for i in range(len(refs)))
        rows = scope.query(
            f"SELECT {_COLS} FROM {_FROM} WHERE c.project_id = :project_id AND c.ref IN ({marks})",
            {f"r{i}": r for i, r in enumerate(refs)},
        )
        by_ref = {}
        for r in rows:
            c = row_to_candidate(r)
            c.score = 1.0
            c.reasons = ["requested explicitly by item id"]
            by_ref[c.item_id] = c
        return [by_ref[r] for r in refs if r in by_ref]

    def handles(self, filters: Filters) -> bool:
        return not filters.kinds or bool(filters.kinds & {"code", "doc", "config"})

    def lexical(self, scope: ProjectScope, fts_query: str, filters: Filters, limit: int) -> list[Candidate]:
        fsql, fparams = _filter_sql(filters)
        with scope.ranked_fts("chunks") as fts:
            rows = scope.query(
                f"SELECT {_COLS}, bm25({fts}, 1.0, 2.0, 1.5) AS rank FROM {fts} "
                f"JOIN chunks c ON c.id = {fts}.rowid "
                "JOIN sources s ON s.id = c.source_id AND s.project_id = c.project_id "
                f"WHERE {fts} MATCH :q AND c.project_id = :project_id{fsql} ORDER BY rank LIMIT :lim",
                {"q": fts_query, "lim": limit, **fparams},
            )
        out = []
        for r in rows:
            c = row_to_candidate(r)
            c.lexical = max(0.0, -float(r["rank"]))
            out.append(c)
        return out

    def _allowed(self, scope: ProjectScope, filters: Filters) -> set[int] | None:
        if not (filters.has_chunk_filters or filters.kinds):
            return None
        fsql, fparams = _filter_sql(filters)
        rows = scope.query(f"SELECT c.id AS cid FROM {_FROM} WHERE c.project_id = :project_id{fsql}", fparams)
        return {int(r["cid"]) for r in rows}

    def semantic(
        self, scope: ProjectScope, qvec: list[float], filters: Filters, limit: int, min_score: float
    ) -> list[Candidate]:
        allowed = self._allowed(scope, filters)
        if allowed is not None and not allowed:
            return []
        hits = [(oid, cos) for oid, cos in self.embeddings.search(scope, qvec, "chunk", limit, allowed) if cos >= min_score]
        if not hits:
            return []
        by_id = {oid: cos for oid, cos in hits}
        marks = ",".join(f":i{n}" for n in range(len(hits)))
        rows = scope.query(
            f"SELECT {_COLS} FROM {_FROM} WHERE c.project_id = :project_id AND c.id IN ({marks})",
            {f"i{n}": oid for n, (oid, _) in enumerate(hits)},
        )
        out = []
        for r in rows:
            c = row_to_candidate(r)
            c.semantic = by_id[int(r["cid"])]
            out.append(c)
        return out
