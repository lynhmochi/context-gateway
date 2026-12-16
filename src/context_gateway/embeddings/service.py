"""EmbeddingService: provider + per-project embedding cache + vector backend, with graceful degradation."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..errors import EmbeddingUnavailable
from ..log import get_logger
from ..storage.db import Database
from ..storage.maintenance import prune_cache
from ..storage.scope import ProjectScope
from ..util import now
from .base import EmbeddingProvider, pack
from .ivf import IvfBackend
from .providers import build_provider
from .vectors import BruteForceBackend, SqliteVecBackend, VectorBackend

log = get_logger("embeddings")
_COOLDOWN_S = 30.0  # after a provider failure, do not retry (and wait on timeouts) for this long


@dataclass
class EmbedBatch:
    vectors: dict[str, bytes] = field(default_factory=dict)  # content_hash -> packed float32
    dim: int = 0
    cache_hits: int = 0
    computed: int = 0
    warning: str | None = None


class EmbeddingService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        provider: EmbeddingProvider | None = None,
        backend: VectorBackend | None = None,
    ):
        self.settings = settings
        self.db = db
        self.provider = provider or build_provider(settings.embedding)
        self.backend_note: str | None = None
        if backend is None and settings.embedding.vector_backend == "sqlite-vec":
            try:
                db.load_sqlite_vec()
            except (ImportError, OSError, sqlite3.Error) as exc:
                self.backend_note = (f"sqlite-vec unavailable ({exc}); using brute-force cosine. Install the "
                                     "sqlite-vec extra and use Python with SQLite extension loading enabled.")
                log.warning(self.backend_note)
            else:
                backend = SqliteVecBackend()
        if backend is None and settings.embedding.vector_backend == "ivf":
            e = settings.embedding
            backend = IvfBackend(min_vectors=e.ivf_min_vectors, nlist=e.ivf_nlist, nprobe=e.ivf_nprobe, cache_mb=e.ivf_cache_mb)
        self.backend = backend or BruteForceBackend()
        self._failed_until = 0.0
        self._last_error: str | None = None

    # ------------------------------------------------------------------ availability
    def close(self) -> None:
        if isinstance(self.backend, IvfBackend):
            self.backend.close()

    @property
    def model_key(self) -> str:
        return self.provider.model_key

    def availability(self) -> tuple[bool, str | None]:
        if time.monotonic() < self._failed_until:
            return False, self._last_error
        st = self.provider.check()
        if not st.available:
            self._last_error = st.reason
        return st.available, st.reason

    def _record_failure(self, reason: str) -> None:
        self._failed_until = time.monotonic() + _COOLDOWN_S
        self._last_error = reason
        log.warning("embedding provider unavailable: %s", reason)

    def status(self) -> dict[str, Any]:
        ok, reason = self.availability()
        status: dict[str, Any] = {
            "provider": self.provider.name,
            "model_key": self.provider.model_key,
            "available": ok,
            "reason": reason,
            "vector_backend": self.backend.name,
            "backend_note": self.backend_note,
            "quality": "approximate (feature hashing, no synonyms)" if self.provider.name == "hashing"
            else ("neural embeddings" if ok else "unavailable"),
        }
        if isinstance(self.backend, IvfBackend):
            status["index"] = self.backend.describe()
        return status

    # ------------------------------------------------------------------ indexing side
    def evict_unused(self, scope: ProjectScope) -> int:
        days = self.settings.embedding.cache_retention_days
        if not days or not self.settings.embedding.cache_enabled:
            return 0
        return prune_cache(scope, before=now() - days * 86400)

    def _cache_get(self, scope: ProjectScope, hashes: list[str]) -> dict[str, bytes]:
        found: dict[str, bytes] = {}
        mk = self.provider.model_key
        for i in range(0, len(hashes), 400):
            part = hashes[i : i + 400]
            marks = ",".join(f":h{j}" for j in range(len(part)))
            params: dict[str, Any] = {f"h{j}": h for j, h in enumerate(part)}
            params["mk"] = mk
            where = f"project_id = :project_id AND model_key = :mk AND content_hash IN ({marks})"
            rows = scope.query(f"SELECT content_hash, vec, last_used FROM embedding_cache WHERE {where}", params)
            for r in rows:
                found[r["content_hash"]] = bytes(r["vec"])
            # Coalesce repeated hits; don't dirty a vector page on every force-index.
            t = now()
            if any(r["last_used"] < t - 3600 for r in rows):
                scope.execute(f"UPDATE embedding_cache SET last_used = :t WHERE {where} AND last_used < :cutoff",
                              {**params, "t": t, "cutoff": t - 3600})
        return found

    def embed(self, scope: ProjectScope, items: list[tuple[str, str]]) -> EmbedBatch:
        """items: (content_hash, text). Never raises for provider problems; returns a batch with a warning."""
        batch = EmbedBatch()
        if not items:
            return batch
        unique: dict[str, str] = {}
        for h, t in items:
            unique.setdefault(h, t)
        use_cache = self.settings.embedding.cache_enabled
        cached = self._cache_get(scope, list(unique)) if use_cache else {}
        batch.vectors.update(cached)
        batch.cache_hits = len(cached)
        missing = [(h, t) for h, t in unique.items() if h not in cached]
        if missing:
            ok, reason = self.availability()
            if not ok:
                batch.warning = f"embedding provider unavailable ({reason}); semantic search degraded to lexical"
            else:
                try:
                    bs = self.settings.embedding.batch_size
                    fresh: list[tuple[str, bytes]] = []
                    for i in range(0, len(missing), bs):
                        part = missing[i : i + bs]
                        for (h, _), vec in zip(part, self.provider.embed([t for _, t in part], "document"), strict=True):
                            fresh.append((h, pack(vec)))
                            batch.dim = len(vec)
                    for h, blob in fresh:
                        batch.vectors[h] = blob
                    batch.computed = len(fresh)
                    if use_cache and fresh:
                        scope.executemany(
                            "INSERT OR REPLACE INTO embedding_cache (project_id, model_key, content_hash, dim, vec, last_used) "
                            "VALUES (:project_id, :mk, :h, :dim, :vec, :t)",
                            [{"mk": self.provider.model_key, "h": h, "dim": batch.dim, "vec": b, "t": now()} for h, b in fresh],
                        )
                except EmbeddingUnavailable as exc:
                    self._record_failure(str(exc))
                    batch.warning = f"embedding provider unavailable ({exc}); semantic search degraded to lexical"
        if batch.vectors and not batch.dim:
            batch.dim = len(next(iter(batch.vectors.values()))) // 4
        return batch

    def store(self, scope: ProjectScope, owner_type: str, rows: list[tuple[int, str]], batch: EmbedBatch) -> None:
        out = [(oid, h, batch.vectors[h], batch.dim) for oid, h in rows if h in batch.vectors]
        if out:
            self.backend.upsert(scope, owner_type, self.provider.model_key, out)

    def backfill(self, scope: ProjectScope, limit: int = 5000) -> int:
        """Embed chunks that have no vector for the active model (provider came back / model changed)."""
        ok, _ = self.availability()
        if not ok:
            return 0
        mk = self.provider.model_key
        rows = scope.query(
            "SELECT c.id, c.content_hash, c.content FROM chunks c WHERE c.project_id = :project_id AND c.id NOT IN "
            "(SELECT v.owner_id FROM vectors v WHERE v.project_id = :project_id AND v.owner_type = 'chunk' "
            "AND v.model_key = :mk) LIMIT :lim",
            {"mk": mk, "lim": limit},
        )
        stale = scope.scalar(
            "SELECT COUNT(*) FROM vectors WHERE project_id = :project_id AND model_key != :mk", {"mk": mk}, default=0
        )
        if not rows and not stale:
            return 0
        batch = self.embed(scope, [(r["content_hash"], r["content"]) for r in rows]) if rows else EmbedBatch()
        stored = 0
        if rows and batch.vectors:
            with scope.transaction():
                # Never resurrect vectors for chunks removed while the provider was running.
                owners = []
                for i in range(0, len(rows), 400):
                    ids = {f"id{j}": r["id"] for j, r in enumerate(rows[i : i + 400])}
                    marks = ",".join(f":{key}" for key in ids)
                    owners.extend((int(r["id"]), r["content_hash"]) for r in scope.query(
                        f"SELECT id, content_hash FROM chunks WHERE project_id = :project_id AND id IN ({marks})", ids))
                stored = sum(h in batch.vectors for _, h in owners)
                if not stored:
                    return 0
                self.store(scope, "chunk", owners, batch)
                scope.bump_data_version()
        if stale and (not rows or batch.vectors):
            scope.execute("DELETE FROM vectors WHERE project_id = :project_id AND model_key != :mk", {"mk": mk})
        return stored

    # ------------------------------------------------------------------ query side
    def embed_query(self, text: str) -> tuple[list[float] | None, str | None]:
        ok, reason = self.availability()
        if not ok:
            return None, f"semantic search unavailable ({reason}); using lexical retrieval only"
        try:
            return self.provider.embed([text], "query")[0], None
        except EmbeddingUnavailable as exc:
            self._record_failure(str(exc))
            return None, f"semantic search unavailable ({exc}); using lexical retrieval only"

    def search(
        self,
        scope: ProjectScope,
        query_vec: list[float],
        owner_type: str = "chunk",
        top_k: int = 40,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        return self.backend.search(scope, owner_type, self.provider.model_key, query_vec, top_k, allowed)

    def vector_count(self, scope: ProjectScope, owner_type: str = "chunk") -> int:
        return self.backend.count(scope, owner_type, self.provider.model_key)
