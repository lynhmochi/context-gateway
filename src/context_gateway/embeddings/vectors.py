"""Vector search backends. The default is exact brute-force cosine over the stored vectors (pure Python, cached
per project and invalidated by the project's data_version). The interface lets an ANN/sqlite-vec backend slot in."""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from array import array
from operator import mul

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


class BruteForceBackend(VectorBackend):
    name = "bruteforce"

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, str], tuple[int, list[int], list[array]]] = {}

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
            (sum(map(mul, q, v)), oid)
            for oid, v in zip(ids, vecs, strict=True)
            if len(v) == len(q) and (allowed is None or oid in allowed)
        )
        best = heapq.nlargest(top_k, scored)
        return [(oid, float(s)) for s, oid in best]

    def count(self, scope: ProjectScope, owner_type: str, model_key: str) -> int:
        return int(
            scope.scalar(
                "SELECT COUNT(*) FROM vectors WHERE project_id = :project_id AND owner_type = :t AND model_key = :mk",
                {"t": owner_type, "mk": model_key},
                default=0,
            )
        )


__all__ = ["BruteForceBackend", "VectorBackend", "pack"]
