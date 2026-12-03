"""Exact vector search over a shared, portable float32 store: Python or optional native SQLite cosine."""

from __future__ import annotations

import heapq
import json
import math
from abc import ABC, abstractmethod
from array import array

from ..storage.scope import ProjectScope
from .base import pack, unpack


class VectorBackend(ABC):
    name = "backend"

    @abstractmethod
    def upsert(self, scope: ProjectScope, owner_type: str, model_key: str, rows: list[tuple[int, str, bytes, int]]) -> None:
        """rows: (owner_id, content_hash, packed_vector, dim)."""

    @abstractmethod
    def delete(self, scope: ProjectScope, owner_type: str, owner_ids: list[int]) -> None: ...

    @abstractmethod
    def search(
        self,
        scope: ProjectScope,
        owner_type: str,
        model_key: str,
        query: list[float],
        top_k: int,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return (owner_id, cosine) sorted best-first. Vectors are expected to be L2-normalised."""

    @abstractmethod
    def count(self, scope: ProjectScope, owner_type: str, model_key: str) -> int: ...


class _StoredVectors(VectorBackend):
    def upsert(self, scope: ProjectScope, owner_type: str, model_key: str, rows: list[tuple[int, str, bytes, int]]) -> None:
        scope.executemany(
            "INSERT OR REPLACE INTO vectors (project_id, owner_type, owner_id, model_key, dim, vec, content_hash) "
            "VALUES (:project_id, :t, :oid, :mk, :dim, :vec, :h)",
            [{"t": owner_type, "oid": oid, "mk": model_key, "dim": dim, "vec": vec, "h": h} for oid, h, vec, dim in rows],
        )

    def delete(self, scope: ProjectScope, owner_type: str, owner_ids: list[int]) -> None:
        scope.executemany(
            "DELETE FROM vectors WHERE project_id = :project_id AND owner_type = :t AND owner_id = :oid",
            [{"t": owner_type, "oid": oid} for oid in owner_ids],
        )

    def count(self, scope: ProjectScope, owner_type: str, model_key: str) -> int:
        return int(
            scope.scalar(
                "SELECT COUNT(*) FROM vectors WHERE project_id = :project_id AND owner_type = :t AND model_key = :mk",
                {"t": owner_type, "mk": model_key},
                default=0,
            )
        )


class BruteForceBackend(_StoredVectors):
    name = "bruteforce"

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, str], tuple[int, list[int], list[array]]] = {}

    def _load(self, scope: ProjectScope, owner_type: str, model_key: str) -> tuple[list[int], list[array]]:
        key = (scope.project_id, owner_type, model_key)
        version = scope.data_version()
        hit = self._cache.get(key)
        if hit and hit[0] == version:
            return hit[1], hit[2]
        rows = scope.query(
            "SELECT owner_id, vec FROM vectors WHERE project_id = :project_id AND owner_type = :t AND model_key = :mk",
            {"t": owner_type, "mk": model_key},
        )
        ids = [int(r["owner_id"]) for r in rows]
        vecs = [unpack(r["vec"]) for r in rows]
        self._cache[key] = (version, ids, vecs)
        return ids, vecs

    def evict(self, project_id: str, owner_type: str, model_key: str) -> None:
        self._cache.pop((project_id, owner_type, model_key), None)

    def search(
        self,
        scope: ProjectScope,
        owner_type: str,
        model_key: str,
        query: list[float],
        top_k: int,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if not query:
            return []
        ids, vecs = self._load(scope, owner_type, model_key)
        q = array("f", query)
        scored = (
            (math.sumprod(q, v), oid)
            for oid, v in zip(ids, vecs, strict=True)
            if len(v) == len(q) and (allowed is None or oid in allowed)
        )
        best = heapq.nlargest(top_k, scored)
        return [(oid, float(s)) for s, oid in best]


class SqliteVecBackend(_StoredVectors):
    name = "sqlite-vec"

    def search(
        self, scope: ProjectScope, owner_type: str, model_key: str, query: list[float], top_k: int,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if not query or top_k <= 0 or (allowed is not None and not allowed):
            return []
        # A single JSON parameter also works for allowlists larger than SQLite's host-parameter limit.
        subset = " AND owner_id IN (SELECT value FROM json_each(:ids))" if allowed is not None else ""
        # sqlite-vec yields NULL for a zero vector; the normalized dot product in the Python backend is zero.
        rows = scope.query(
            "SELECT owner_id, COALESCE(1.0 - vec_distance_cosine(vec, :q), 0.0) AS score FROM vectors "
            "WHERE project_id = :project_id AND owner_type = :t AND model_key = :mk AND dim = :dim"
            + subset + " ORDER BY score DESC, owner_id DESC LIMIT :k",
            {"q": pack(query), "t": owner_type, "mk": model_key, "dim": len(query), "k": top_k,
             "ids": json.dumps(list(allowed)) if allowed is not None else None},
        )
        return [(int(r["owner_id"]), float(r["score"])) for r in rows]


__all__ = ["BruteForceBackend", "SqliteVecBackend", "VectorBackend", "pack"]
