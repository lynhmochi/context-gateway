"""Memory as a retrieval corpus: candidate source (FTS5 + vectors), receipt resolver, and the assembly provider."""

from __future__ import annotations

import sqlite3
from typing import Any

from ..assembly.receipts import ItemInfo
from ..config import MemorySettings
from ..embeddings.service import EmbeddingService
from ..retrieval.types import Candidate, Filters
from ..storage.scope import ProjectScope
from ..util import jloads, sha256_text
from .types import LEVELS, is_stale, quality_factor


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def memory_state_hash(r: sqlite3.Row) -> str:
    """Fingerprint of a memory as delivered: its text plus the version and the authority/validity fields shown with it.
    Every memory write bumps the version, so any change (status, epistemic status, tags, metadata) yields a new value."""
    return sha256_text("|".join((
        r["content_hash"], str(int(r["version"])), r["status"], r["epistemic_status"], r["kind"], str(int(r["level"])),
        str(int(bool(r["protected"]))),
    )))


def row_to_candidate(r: sqlite3.Row, cfg: MemorySettings) -> Candidate:
    level, kind = int(r["level"]), r["kind"]
    tags = jloads(r["tags_json"], [])
    meta = jloads(r["metadata_json"], {})
    stale = is_stale(level, float(r["updated_at"]), r["last_verified_at"], cfg)
    extra: dict[str, Any] = {
        "location": f"memory/L{level} {kind}: {r['title']}",
        "level": level, "memory_kind": kind, "epistemic_status": r["epistemic_status"],
        "confidence": round(float(r["confidence"]), 2), "importance": round(float(r["importance"]), 2),
        "protected": bool(r["protected"]), "version": int(r["version"]), "status": r["status"], "stale": stale,
        "tags": tags, "state_hash": memory_state_hash(r),
        "_half_life_days": cfg.half_life_days.get(level, 120.0),
        "_quality": quality_factor(
            level=level, epistemic=r["epistemic_status"], confidence=float(r["confidence"]), importance=float(r["importance"]),
            updated_at=float(r["updated_at"]), verified_at=r["last_verified_at"], status=r["status"], cfg=cfg,
        ),
    }
    if kind in ("decision", "constraint") or bool(r["protected"]):
        # a shortened decision/constraint/protected memory can silently change its meaning: full text or pointer only
        extra["no_condense"] = True
        if meta.get("decision_status") == "proposed":
            extra["category"] = "project_knowledge"
    return Candidate(
        item_id=r["ref"], kind="memory", source_id=r["ref"], content=r["content"], token_count=int(r["token_count"]),
        content_hash=r["content_hash"], title=r["title"], last_modified=float(r["updated_at"]), extra=extra,
    )


class MemorySource:
    """Opt-in corpus (`kinds` must include 'memory'): memories never leak into plain code/doc searches."""

    name = "memory"

    def __init__(self, cfg: MemorySettings, embeddings: EmbeddingService):
        self.cfg = cfg
        self.embeddings = embeddings

    def handles(self, filters: Filters) -> bool:
        return bool(filters.kinds and "memory" in filters.kinds)

    @staticmethod
    def _where(f: Filters) -> tuple[str, dict[str, Any]]:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if not f.include_archived:
            clauses.append("m.status = 'active'")
        if f.levels:
            clauses.append(f"m.level IN ({','.join(f':ml{i}' for i in range(len(f.levels)))})")
            params.update({f"ml{i}": int(v) for i, v in enumerate(f.levels)})
        if f.memory_kinds:
            clauses.append(f"m.kind IN ({','.join(f':mk{i}' for i in range(len(f.memory_kinds)))})")
            params.update({f"mk{i}": v for i, v in enumerate(f.memory_kinds)})
        if f.epistemic:
            clauses.append(f"m.epistemic_status IN ({','.join(f':me{i}' for i in range(len(f.epistemic)))})")
            params.update({f"me{i}": v for i, v in enumerate(f.epistemic)})
        for i, tg in enumerate(f.tags or []):
            clauses.append(f"m.tags_json LIKE :mt{i} ESCAPE '\\'")
            params[f"mt{i}"] = '%"' + _like_escape(tg.lower().strip()) + '"%'
        if f.modified_after:
            clauses.append("m.updated_at >= :mmod")
            params["mmod"] = f.modified_after
        return (" AND " + " AND ".join(clauses)) if clauses else "", params

    def lexical(self, scope: ProjectScope, fts_query: str, filters: Filters, limit: int) -> list[Candidate]:
        where, params = self._where(filters)
        with scope.ranked_fts("memories") as fts:
            rows = scope.query(
                f"SELECT m.*, bm25({fts}, 3.0, 1.0, 1.5, 1.0) AS rank FROM {fts} "
                f"JOIN memories m ON m.id = {fts}.rowid "
                f"WHERE {fts} MATCH :q AND m.project_id = :project_id{where} ORDER BY rank LIMIT :lim",
                {"q": fts_query, "lim": limit, **params},
            )
        out = []
        for r in rows:
            c = row_to_candidate(r, self.cfg)
            c.lexical = max(0.0, -float(r["rank"]))
            out.append(c)
        return out

    def semantic(
        self, scope: ProjectScope, qvec: list[float], filters: Filters, limit: int, min_score: float
    ) -> list[Candidate]:
        where, params = self._where(filters)
        allowed = {int(r["id"]) for r in scope.query(f"SELECT m.id FROM memories m WHERE m.project_id = :project_id{where}", params)}
        if not allowed:
            return []
        hits = [(oid, cos) for oid, cos in self.embeddings.search(scope, qvec, "memory", limit, allowed) if cos >= min_score]
        if not hits:
            return []
        by_id = dict(hits)
        marks = ",".join(f":i{n}" for n in range(len(hits)))
        rows = scope.query(
            f"SELECT m.* FROM memories m WHERE m.project_id = :project_id AND m.id IN ({marks})",
            {f"i{n}": oid for n, (oid, _) in enumerate(hits)},
        )
        out = []
        for r in rows:
            c = row_to_candidate(r, self.cfg)
            c.semantic = by_id[int(r["id"])]
            out.append(c)
        return out


class MemoryResolver:
    """Receipt-side lookup so context receipts and provenance cover memories as well as file chunks."""

    name = "memory"

    def __init__(self, cfg: MemorySettings):
        self.cfg = cfg

    def lookup(self, scope: ProjectScope, item_ids: list[str]) -> dict[str, ItemInfo]:
        ids = [i for i in dict.fromkeys(item_ids) if i.startswith("mem_")]
        if not ids:
            return {}
        marks = ",".join(f":r{i}" for i in range(len(ids)))
        rows = scope.query(
            f"SELECT * FROM memories WHERE project_id = :project_id AND ref IN ({marks})",
            {f"r{i}": r for i, r in enumerate(ids)},
        )
        out: dict[str, ItemInfo] = {}
        for r in rows:
            who = r["author"] or "unknown author"
            out[r["ref"]] = ItemInfo(
                item_id=r["ref"], content_hash=r["content_hash"], source_id=r["ref"], kind="memory",
                location=f"memory/L{int(r['level'])} {r['kind']}: {r['title']}", tokens=int(r["token_count"]),
                last_modified=float(r["updated_at"]), created_at=float(r["created_at"]), source_type="memory",
                state_hash=memory_state_hash(r), status=r["status"],
                extra={
                    "origin": f"project memory written by {who} (epistemic status: {r['epistemic_status']}); stored text, not an original source file",
                    "memory_level": f"L{int(r['level'])} {LEVELS.get(int(r['level']), '')}", "memory_kind": r["kind"],
                    "epistemic_status": r["epistemic_status"], "confidence": round(float(r["confidence"]), 2),
                    "status": r["status"], "version": int(r["version"]), "source_uri": r["source_uri"],
                    "created_by": r["author"], "parent_memory": r["parent_ref"],
                },
            )
        return out


class MemoryAssemblyProvider:
    """Adds memories that should accompany *any* task: active, accepted decisions/constraints above the importance bar
    (or explicitly flagged `metadata.always_include`). Every such memory is a required item: it is delivered whole
    or, when the budget cannot hold it, the package is reported over budget - never silently dropped or condensed.
    Relevance search still finds the rest."""

    def __init__(self, cfg: MemorySettings):
        self.cfg = cfg

    def __call__(self, scope: ProjectScope, req: Any, profile: Any) -> list[Candidate]:
        rows = scope.query(
            "SELECT * FROM memories WHERE project_id = :project_id AND status = 'active' AND level >= 1 AND "
            "((kind IN ('decision','constraint') AND importance >= :imp) OR metadata_json LIKE '%\"always_include\":true%') "
            "ORDER BY importance DESC, updated_at DESC",
            {"imp": self.cfg.always_include_importance},
        )
        out = []
        for r in rows:
            c = row_to_candidate(r, self.cfg)
            c.score = 0.7
            c.extra["required"] = True
            c.extra["no_condense"] = True
            c.reasons = [f"standing {r['kind']} (importance {float(r['importance']):.2f}) applies to all work in this project"]
            out.append(c)
        return out
