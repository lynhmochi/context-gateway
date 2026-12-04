"""Optional approximate vector search: an inverted-file (IVF-flat) index over the shared `vectors` table.

The portable table stays the single source of truth. The index only keeps, per `(project, owner type, model, dim)`,
the cluster centroids, the owner ids of each cluster and each owner's content hash (so a change made by another
process can be diffed); candidate vectors are read from SQLite per query and the most recently used ones are kept
in a byte-capped cache (`cache_mb`). Memory is therefore about `n * ~150 B + nlist * dim * 8 B + cache_mb` rather than
all the vectors, and at most `max_indexes` spaces are kept.
A query scores the centroids, probes the nearest `nprobe` lists and ranks only those candidates with the exact dot
product. Whatever it cannot serve safely (too few vectors, index still building or failed, too many changes to
apply in-line) goes to the exact scan, so a request never errors and never mixes vector spaces.
"""

from __future__ import annotations

import heapq
import json
import math
import random
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from ..log import get_logger
from ..storage.scope import ProjectScope
from .base import unpack
from .vectors import BruteForceBackend, _StoredVectors

log = get_logger("embeddings.ivf")

_SAMPLE_PER_LIST = 24  # k-means is trained on at most nlist * 24 vectors
_ITERATIONS = 3
_BATCH = 256
_INLINE_CHANGES = 128  # more changed/removed vectors than this are not patched during a request; the index is rebuilt
_FETCH_CHUNK = 500
_RETRY_S = 60.0
_SEED = 0x1BF5

Key = tuple[str, str, str, int]  # project, owner type, model key, dim


@dataclass
class _Index:
    centroids: list[list[float]] = field(default_factory=list)
    lists: list[list[int]] = field(default_factory=list)
    where: dict[int, int] = field(default_factory=dict)  # owner id -> list number
    hashes: dict[int, str] = field(default_factory=dict)  # owner id -> content hash when last synced
    version: int = -1  # projects.data_version when last synced
    built_n: int = 0
    ready: bool = False
    building: bool = False
    error: str | None = None
    retry_at: float = 0.0
    build_s: float = 0.0


def _entry_bytes(dim: int) -> int:
    return dim * 4 + 200  # float32 payload plus the array, tuple and key objects around it


def _nearest(v: Any, centroids: list[list[float]]) -> int:
    scores = [math.sumprod(v, c) for c in centroids]
    return scores.index(max(scores))


class IvfBackend(_StoredVectors):
    name = "ivf"

    def __init__(
        self, *, min_vectors: int = 20000, nlist: int = 0, nprobe: int = 0, max_indexes: int = 4, duty: float = 0.5,
        cache_mb: int = 64, exact: BruteForceBackend | None = None,
    ) -> None:
        self.cache_bytes = max(0, cache_mb) * 1024 * 1024
        self._vcache: OrderedDict[tuple[str, str, str, int, int], tuple[str, Any]] = OrderedDict()
        self._vbytes = 0
        self.min_vectors = max(1, min_vectors)
        self.nlist = max(0, nlist)
        self.nprobe = max(0, nprobe)
        self.max_indexes = max(1, max_indexes)
        self.duty = min(1.0, max(0.05, duty))  # share of wall time the background build may use
        self._exact = exact or BruteForceBackend()
        self._lock = threading.RLock()  # guards the index map and index contents; never held across a database call
        self._stop = threading.Event()
        self._indexes: OrderedDict[Key, _Index] = OrderedDict()
        self._threads: dict[Key, threading.Thread] = {}
        self._counts: dict[tuple[str, str, str], tuple[int, int]] = {}  # (project, type, model) -> (version, n)

    # ------------------------------------------------------------------ writes keep the exact path and indexes honest
    def upsert(self, scope: ProjectScope, owner_type: str, model_key: str, rows: list[tuple[int, str, bytes, int]]) -> None:
        super().upsert(scope, owner_type, model_key, rows)
        self._stale(scope.project_id)

    def delete(self, scope: ProjectScope, owner_type: str, owner_ids: list[int]) -> None:
        super().delete(scope, owner_type, owner_ids)
        self._stale(scope.project_id)

    def _stale(self, project_id: str) -> None:
        with self._lock:
            for key, idx in self._indexes.items():
                if key[0] == project_id:
                    idx.version = -1
            for key in [k for k in self._counts if k[0] == project_id]:
                del self._counts[key]

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            threads = list(self._threads.values())
        for t in threads:
            t.join(timeout=10)
        with self._lock:
            self._indexes.clear()
            self.clear_cache()

    def clear_cache(self) -> None:
        with self._lock:
            self._vcache.clear()
            self._vbytes = 0

    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "min_vectors": self.min_vectors,
                "vector_cache": {"entries": len(self._vcache), "bytes": self._vbytes, "limit_bytes": self.cache_bytes},
                "indexes": [
                    {"project_id": k[0], "owner_type": k[1], "model_key": k[2], "dim": k[3], "ready": i.ready,
                     "building": i.building, "lists": len(i.lists), "vectors": len(i.where), "error": i.error,
                     "build_s": round(i.build_s, 2)}
                    for k, i in self._indexes.items()
                ],
            }

    def wait_ready(self, scope: ProjectScope, owner_type: str, model_key: str, dim: int, timeout: float = 900.0) -> bool:
        """Start the index of one vector space if needed and wait for it; for tests and benchmarks."""
        key: Key = (scope.project_id, owner_type, model_key, dim)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._index_for(scope, owner_type, model_key, dim) is not None:
                return True
            with self._lock:
                idx, thread = self._indexes.get(key), self._threads.get(key)
            if idx is None or idx.error:
                return False
            if thread is not None:
                thread.join(timeout=0.2)
        return False

    # ------------------------------------------------------------------ search
    def _count(self, scope: ProjectScope, owner_type: str, model_key: str, version: int) -> int:
        key = (scope.project_id, owner_type, model_key)
        with self._lock:
            hit = self._counts.get(key)
        if hit and hit[0] == version:
            return hit[1]
        n = self.count(scope, owner_type, model_key)
        with self._lock:
            self._counts[key] = (version, n)
        return n

    def search(
        self, scope: ProjectScope, owner_type: str, model_key: str, query: list[float], top_k: int,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if not query or top_k <= 0 or (allowed is not None and not allowed):
            return []
        if self._count(scope, owner_type, model_key, scope.data_version()) >= self.min_vectors:
            idx = self._index_for(scope, owner_type, model_key, len(query))
            if idx is not None:
                return self._ann(scope, idx, owner_type, model_key, query, top_k, allowed)
        return self._exact.search(scope, owner_type, model_key, query, top_k, allowed)

    def _index_for(self, scope: ProjectScope, owner_type: str, model_key: str, dim: int) -> _Index | None:
        key: Key = (scope.project_id, owner_type, model_key, dim)
        version = scope.data_version()
        with self._lock:
            idx = self._indexes.get(key)
            if idx is None or (idx.error and time.monotonic() >= idx.retry_at):
                self._begin(scope, key)
                return None
            self._indexes.move_to_end(key)
            if not idx.ready or idx.error:
                return None
            if idx.version == version:
                return idx
        if self._sync(scope, key, idx, version):
            return idx
        with self._lock:  # too much changed to patch: rebuild, serving the exact scan meanwhile
            if self._indexes.get(key) is idx and not idx.building:
                self._begin(scope, key)
        return None

    def _begin(self, scope: ProjectScope, key: Key) -> None:
        """Replace the index of `key` by an empty one and build it on a background thread (caller holds the lock)."""
        if self._stop.is_set():
            return
        idx = _Index(building=True)
        self._indexes[key] = idx
        self._indexes.move_to_end(key)
        while len(self._indexes) > self.max_indexes:
            victim = next((k for k, i in self._indexes.items() if not i.building and k != key), None)
            if victim is None:
                break
            del self._indexes[victim]
            self._exact.evict(victim[0], victim[1], victim[2])
            self._forget(victim)
        t = threading.Thread(target=self._build, args=(scope, key, idx), name=f"ivf-build-{key[0]}", daemon=True)
        self._threads[key] = t
        t.start()

    def _ann(
        self, scope: ProjectScope, idx: _Index, owner_type: str, model_key: str, query: list[float], top_k: int,
        allowed: set[int] | None,
    ) -> list[tuple[int, float]]:
        q = array("f", query).tolist()  # the stored vectors are float32; rank with the same rounding as the exact scan
        with self._lock:
            k, n = len(idx.centroids), len(idx.where)
            nprobe = min(k, self.nprobe or max(4, math.ceil(k * 0.25)))
            if allowed is not None and len(allowed) <= nprobe * max(1, n // max(1, k)):
                cand = [i for i in allowed if i in idx.where]  # a filter this narrow is cheaper to rank exactly
            else:
                order = sorted(range(k), key=lambda c: -math.sumprod(q, idx.centroids[c]))
                cand = []
                for probed, c in enumerate(order, start=1):
                    lst = idx.lists[c]
                    cand.extend(lst if allowed is None else [i for i in lst if i in allowed])
                    # an allowlist keeps probing until enough permitted candidates exist to fill the top-k
                    if probed >= nprobe and (allowed is None or len(cand) >= top_k * 8):
                        break
        scored = ((math.sumprod(q, v), oid) for oid, v in self._vectors(scope, idx, owner_type, model_key, len(q), cand))
        return [(oid, float(s)) for s, oid in heapq.nlargest(top_k, scored)]

    # ------------------------------------------------------------------ reading the table
    def _vectors(
        self, scope: ProjectScope, idx: _Index, owner_type: str, model_key: str, dim: int, ids: list[int]
    ) -> list[tuple[int, Any]]:
        """Candidate vectors: from the byte-capped cache when the cached copy still has the indexed content hash."""
        prefix = (scope.project_id, owner_type, model_key, dim)
        found: list[tuple[int, Any]] = []
        missing: list[int] = []
        with self._lock:
            for oid in ids:
                hit = self._vcache.get((*prefix, oid))
                if hit is not None and hit[0] == idx.hashes.get(oid):
                    self._vcache.move_to_end((*prefix, oid))
                    found.append((oid, hit[1]))
                else:
                    missing.append(oid)
        if missing:
            fetched = self._fetch(scope, owner_type, model_key, dim, missing)
            with self._lock:
                for oid, vec in fetched.items():
                    digest = idx.hashes.get(oid)
                    if digest is not None and self.cache_bytes:
                        old = self._vcache.pop((*prefix, oid), None)
                        if old is not None:
                            self._vbytes -= _entry_bytes(len(old[1]))
                        self._vcache[(*prefix, oid)] = (digest, vec)
                        self._vbytes += _entry_bytes(len(vec))
                while self._vbytes > self.cache_bytes and self._vcache:
                    _, (_, dropped) = self._vcache.popitem(last=False)
                    self._vbytes -= _entry_bytes(len(dropped))
            found.extend(fetched.items())
        return found

    def _forget(self, key: Key) -> None:
        """Drop the cached vectors of one evicted vector space (caller holds the lock)."""
        for k in [k for k in self._vcache if k[:4] == key]:
            self._vbytes -= _entry_bytes(len(self._vcache.pop(k)[1]))
    def _fetch(self, scope: ProjectScope, owner_type: str, model_key: str, dim: int, ids: list[int]) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for i in range(0, len(ids), _FETCH_CHUNK):
            rows = scope.query(
                "SELECT owner_id, vec FROM vectors WHERE project_id = :project_id AND owner_type = :t AND "
                "model_key = :mk AND dim = :dim AND owner_id IN (SELECT value FROM json_each(:ids))",
                {"t": owner_type, "mk": model_key, "dim": dim, "ids": json.dumps(ids[i : i + _FETCH_CHUNK])},
            )
            for r in rows:
                out[int(r["owner_id"])] = unpack(r["vec"])
        return out

    def _hashes(self, scope: ProjectScope, key: Key) -> dict[int, str]:
        rows = scope.query(
            "SELECT owner_id, content_hash FROM vectors WHERE project_id = :project_id AND owner_type = :t AND "
            "model_key = :mk AND dim = :dim",
            {"t": key[1], "mk": key[2], "dim": key[3]},
        )
        return {int(r["owner_id"]): r["content_hash"] for r in rows}

    # ------------------------------------------------------------------ keeping a ready index in step with the table
    def _sync(self, scope: ProjectScope, key: Key, idx: _Index, version: int) -> bool:
        current = self._hashes(scope, key)
        with self._lock:
            removed = [i for i in idx.hashes if i not in current]
            changed = [i for i, h in current.items() if idx.hashes.get(i) != h]
            if not idx.built_n / 2 <= len(current) <= idx.built_n * 2 or len(removed) + len(changed) > _INLINE_CHANGES:
                return False
        vectors = self._fetch(scope, key[1], key[2], key[3], changed)
        with self._lock:
            if self._indexes.get(key) is not idx:
                return False
            for i in removed + changed:
                self._drop(idx, i)
            for i in changed:
                vec = vectors.get(i)
                if vec is None:  # deleted between the two statements; the next sync removes it
                    continue
                c = _nearest(vec.tolist(), idx.centroids)
                idx.lists[c].append(i)
                idx.where[i] = c
            idx.hashes, idx.version = current, version
        return True

    @staticmethod
    def _drop(idx: _Index, owner_id: int) -> None:
        c = idx.where.pop(owner_id, None)
        if c is not None:
            try:
                idx.lists[c].remove(owner_id)
            except ValueError:
                pass

    # ------------------------------------------------------------------ building (background thread)
    def _pace(self, started: float) -> bool:
        """Sleep so the build uses about `duty` of the wall time; False when asked to stop."""
        return not self._stop.wait((time.monotonic() - started) * (1.0 - self.duty) / self.duty)

    def _build(self, scope: ProjectScope, key: Key, idx: _Index) -> None:
        t0 = time.monotonic()
        try:
            version = scope.data_version()
            hashes = self._hashes(scope, key)
            ids = list(hashes)
            n = len(ids)
            if n == 0:
                raise ValueError("no vectors of this dimension")
            k = min(n, self.nlist or min(1024, max(16, round(math.sqrt(n)))))
            rng = random.Random(_SEED)
            sample = [v.tolist() for v in self._fetch(
                scope, key[1], key[2], key[3], rng.sample(ids, min(n, k * _SAMPLE_PER_LIST))).values()]
            if len(sample) < k:
                raise ValueError("vectors changed while the index was being built")
            centroids = [list(v) for v in rng.sample(sample, k)]
            for _ in range(_ITERATIONS):
                started = time.monotonic()
                groups: list[list[list[float]]] = [[] for _ in range(k)]
                for v in sample:
                    groups[_nearest(v, centroids)].append(v)
                if self._stop.is_set():
                    return
                for c, g in enumerate(groups):
                    if not g:
                        centroids[c] = list(rng.choice(sample))
                        continue
                    total = [math.fsum(col) for col in zip(*g, strict=True)]
                    norm = math.sqrt(math.sumprod(total, total))
                    if norm > 0:
                        centroids[c] = [x / norm for x in total]
                if not self._pace(started):
                    return
            lists: list[list[int]] = [[] for _ in range(k)]
            where: dict[int, int] = {}
            for i in range(0, n, _BATCH):
                started = time.monotonic()
                for oid, vec in self._fetch(scope, key[1], key[2], key[3], ids[i : i + _BATCH]).items():
                    c = _nearest(vec.tolist(), centroids)
                    lists[c].append(oid)
                    where[oid] = c
                if not self._pace(started):
                    return
            with self._lock:
                idx.centroids, idx.lists, idx.where, idx.hashes = centroids, lists, where, hashes
                idx.built_n = n
                idx.version = version if len(where) == n else -1  # a vector vanished meanwhile: sync before use
                idx.build_s = time.monotonic() - t0
                idx.ready = True
            self._exact.evict(key[0], key[1], key[2])  # the exact scan's in-memory copy is no longer needed
        except Exception as exc:  # e.g. the database was closed under us; never take the process down
            idx.error, idx.retry_at = f"{type(exc).__name__}: {exc}", time.monotonic() + _RETRY_S
            log.warning("vector index build for %s failed: %s", key[0], idx.error)
        finally:
            with self._lock:
                idx.building = False
                if self._threads.get(key) is threading.current_thread():
                    del self._threads[key]


__all__ = ["IvfBackend"]
