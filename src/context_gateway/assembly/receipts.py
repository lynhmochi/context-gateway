"""Context receipts and delivery tracking: what was handed to whom, at which content hash and detail level.

A receipt (package id + per-item ids/hashes/tokens + timestamp) is what lets a later request ask for incremental
context: previously delivered items with unchanged content are skipped, changed ones are re-sent as updates."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..errors import InvalidInput, NotFound
from ..storage.scope import ProjectScope
from ..util import iso, jdumps, jloads, now

RANK = {"reference": 1, "condensed": 2, "full": 3}  # detail level; higher = more content delivered
DELIVERABLE_TYPES = ("chunk", "memory")
_MAX_PREVIOUS = 500


@dataclass
class ItemInfo:
    item_id: str
    content_hash: str
    source_id: str
    kind: str
    location: str
    tokens: int = 0
    last_modified: float | None = None
    created_at: float | None = None
    source_type: str = "file"
    path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def provenance(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "path": self.path,
            "source_id": self.source_id,
            "content_hash": self.content_hash,
            "created_at": iso(self.created_at),
            "last_modified": iso(self.last_modified),
            "parent_document": self.path,
            "origin": "original source (indexed copy; never a generated summary)",
            **self.extra,
        }


class ItemResolver(Protocol):
    """Looks up the CURRENT state of gateway items by id (chunks today, memories in the memory engine)."""

    name: str

    def lookup(self, scope: ProjectScope, item_ids: list[str]) -> dict[str, ItemInfo]: ...


class ChunkResolver:
    name = "chunks"

    def lookup(self, scope: ProjectScope, item_ids: list[str]) -> dict[str, ItemInfo]:
        ids = list(dict.fromkeys(item_ids))
        if not ids:
            return {}
        marks = ",".join(f":r{i}" for i in range(len(ids)))
        rows = scope.query(
            "SELECT c.ref, c.kind, c.content_hash, c.token_count, c.start_line, c.end_line, s.path, s.modified_at, "
            "s.created_at FROM chunks c JOIN sources s ON s.id = c.source_id AND s.project_id = c.project_id "
            f"WHERE c.project_id = :project_id AND c.ref IN ({marks})",
            {f"r{i}": r for i, r in enumerate(ids)},
        )
        return {
            r["ref"]: ItemInfo(
                item_id=r["ref"], content_hash=r["content_hash"], source_id=f"file:{r['path']}", kind=r["kind"],
                location=f"{r['path']}:{r['start_line']}-{r['end_line']}", tokens=int(r["token_count"]),
                last_modified=r["modified_at"], created_at=r["created_at"], path=r["path"],
            )
            for r in rows
        }


@dataclass
class Prev:
    hash: str
    rank: int
    package_id: str | None = None
    assumed: bool = False  # no delivery record: derived from the id the coordinator listed
    prefix: bool = False  # `id@hashprefix` form

    def same_content(self, current_hash: str) -> bool:
        return current_hash.startswith(self.hash) if self.prefix else current_hash == self.hash


@dataclass
class PreviousContext:
    items: dict[str, Prev] = field(default_factory=dict)
    packages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class ReceiptStore:
    def __init__(self) -> None:
        self.resolvers: list[ItemResolver] = [ChunkResolver()]

    def add_resolver(self, resolver: ItemResolver) -> None:
        self.resolvers.append(resolver)

    def lookup(self, scope: ProjectScope, item_ids: list[str]) -> dict[str, ItemInfo]:
        out: dict[str, ItemInfo] = {}
        remaining = list(dict.fromkeys(item_ids))
        for r in self.resolvers:
            if not remaining:
                break
            found = r.lookup(scope, remaining)
            out.update(found)
            remaining = [i for i in remaining if i not in found]
        return out

    # ------------------------------------------------------------------ persistence
    def save(
        self,
        scope: ProjectScope,
        *,
        package_id: str,
        task: str,
        role: str | None,
        profile: str,
        budget: int,
        package_tokens: int,
        token_method: str,
        previous_ids: list[str],
        explain: dict[str, Any],
        items: list[dict[str, Any]],
        created_at: float,
        query: str,
    ) -> None:
        with scope.transaction():
            scope.insert(
                "context_receipts",
                {
                    "package_id": package_id, "task": task, "role": role, "profile": profile, "budget": budget,
                    "package_tokens": package_tokens, "token_method": token_method,
                    "previous_ids_json": jdumps(previous_ids), "explain_json": jdumps(explain), "created_at": created_at,
                },
            )
            scope.executemany(
                "INSERT INTO receipt_items (project_id, package_id, item_id, item_type, source_id, kind, category, "
                "representation, status, content_hash, location, tokens, score, reason, last_modified) VALUES "
                "(:project_id, :package_id, :item_id, :item_type, :source_id, :kind, :category, :representation, "
                ":status, :content_hash, :location, :tokens, :score, :reason, :last_modified)",
                [{"package_id": package_id, **it} for it in items],
            )
            scope.executemany(
                "INSERT INTO retrieval_log (project_id, ts, tool, query, item_id, source_id, content_hash, score, "
                "package_id) VALUES (:project_id, :ts, 'context_assemble', :query, :item_id, :source_id, "
                ":content_hash, :score, :package_id)",
                [
                    {"ts": created_at, "query": query[:500], "item_id": it["item_id"], "source_id": it["source_id"],
                     "content_hash": it["content_hash"], "score": it["score"], "package_id": package_id}
                    for it in items
                    if it["item_type"] in DELIVERABLE_TYPES
                ],
            )

    def log_retrievals(self, scope: ProjectScope, tool: str, query: str | None, rows: list[tuple[str, str, str, float | None]]) -> None:
        """rows: (item_id, source_id, content_hash, score). Best-effort provenance trail; never raises."""
        if not rows:
            return
        try:
            t = now()
            scope.executemany(
                "INSERT INTO retrieval_log (project_id, ts, tool, query, item_id, source_id, content_hash, score) "
                "VALUES (:project_id, :ts, :tool, :query, :item_id, :source_id, :content_hash, :score)",
                [
                    {"ts": t, "tool": tool, "query": (query or "")[:500], "item_id": i, "source_id": s,
                     "content_hash": h, "score": sc}
                    for i, s, h, sc in rows
                ],
            )
        except sqlite3.Error:
            pass

    def get(self, scope: ProjectScope, package_id: str) -> sqlite3.Row:
        row = scope.query_one(
            "SELECT * FROM context_receipts WHERE project_id = :project_id AND package_id = :p", {"p": package_id}
        )
        if row is None:
            raise NotFound(
                f"no context package {package_id!r} in this project",
                hint="package ids come from context_assemble; they are scoped to the project that created them",
            )
        return row

    def package_items(self, scope: ProjectScope, package_id: str) -> list[sqlite3.Row]:
        return scope.query(
            "SELECT * FROM receipt_items WHERE project_id = :project_id AND package_id = :p ORDER BY id", {"p": package_id}
        )

    def history(self, scope: ProjectScope, item_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = scope.query(
            "SELECT ts, tool, query, score, package_id, content_hash FROM retrieval_log "
            "WHERE project_id = :project_id AND item_id = :i ORDER BY id DESC LIMIT :n",
            {"i": item_id, "n": limit},
        )
        return [
            {"at": iso(r["ts"]), "tool": r["tool"], "query": r["query"], "score": r["score"],
             "package_id": r["package_id"], "content_hash": (r["content_hash"] or "")[:12]}
            for r in rows
        ]

    def deliveries(self, scope: ProjectScope, item_id: str, limit: int = 10) -> list[dict[str, Any]]:
        rows = scope.query(
            "SELECT r.package_id, r.created_at, r.profile, i.representation, i.status, i.content_hash, i.score, i.reason, "
            "i.tokens FROM receipt_items i JOIN context_receipts r ON r.package_id = i.package_id AND r.project_id = i.project_id "
            "WHERE i.project_id = :project_id AND i.item_id = :i ORDER BY r.created_at DESC LIMIT :n",
            {"i": item_id, "n": limit},
        )
        return [
            {"package_id": r["package_id"], "delivered_at": iso(r["created_at"]), "profile": r["profile"],
             "representation": r["representation"], "status": r["status"], "content_hash": (r["content_hash"] or "")[:12],
             "score": r["score"], "reason": r["reason"], "tokens": r["tokens"]}
            for r in rows
        ]

    def recent_packages(self, scope: ProjectScope, limit: int = 20) -> list[dict[str, Any]]:
        rows = scope.query(
            "SELECT package_id, task, profile, budget, package_tokens, created_at FROM context_receipts "
            "WHERE project_id = :project_id ORDER BY created_at DESC LIMIT :n",
            {"n": limit},
        )
        return [
            {"package_id": r["package_id"], "task": r["task"][:120], "profile": r["profile"], "budget": r["budget"],
             "package_tokens": r["package_tokens"], "created_at": iso(r["created_at"])}
            for r in rows
        ]

    # ------------------------------------------------------------------ previously-delivered tracking
    def resolve_previous(self, scope: ProjectScope, ids: list[str]) -> PreviousContext:
        out = PreviousContext()
        seen = list(dict.fromkeys(i.strip() for i in ids if isinstance(i, str) and i.strip()))
        if len(seen) > _MAX_PREVIOUS:
            raise InvalidInput(f"previous_context_ids is limited to {_MAX_PREVIOUS} ids")
        pkgs = [i for i in seen if i.startswith("pkg_")]
        bare = [i for i in seen if not i.startswith("pkg_")]
        rows_by_pkg: list[tuple[float, str, list[sqlite3.Row]]] = []
        for p in pkgs:
            rec = scope.query_one(
                "SELECT package_id, created_at FROM context_receipts WHERE project_id = :project_id AND package_id = :p",
                {"p": p},
            )
            if rec is None:
                out.warnings.append(f"previous_context_id {p!r} is not a known package in this project; ignored")
                continue
            out.packages.append(p)
            rows_by_pkg.append((rec["created_at"], p, self.package_items(scope, p)))
        for _, pkg, rows in sorted(rows_by_pkg, key=lambda t: t[0]):  # oldest first: the newest delivery wins
            for r in rows:
                if r["item_type"] not in DELIVERABLE_TYPES:
                    continue
                cur = out.items.get(r["item_id"])
                entry = Prev(hash=r["content_hash"], rank=RANK.get(r["representation"], 1), package_id=pkg)
                if cur is None or cur.hash != entry.hash or entry.rank > cur.rank:
                    out.items[r["item_id"]] = entry
        for raw in bare:
            ref, _, hp = raw.partition("@")
            if hp:
                out.items[ref] = Prev(hash=hp.lower(), rank=RANK["full"], prefix=True)
                continue
            row = scope.query_one(
                "SELECT content_hash, representation, package_id FROM receipt_items WHERE project_id = :project_id "
                "AND item_id = :i AND item_type IN ('chunk','memory') ORDER BY id DESC LIMIT 1",
                {"i": ref},
            )
            if row is not None:
                out.items[ref] = Prev(row["content_hash"], RANK.get(row["representation"], 1), row["package_id"])
                continue
            info = self.lookup(scope, [ref]).get(ref)
            if info is not None:
                out.items[ref] = Prev(info.content_hash, RANK["full"], assumed=True)
            else:
                out.warnings.append(f"previous_context_id {ref!r} is not a known package or item in this project; ignored")
        return out

    # ------------------------------------------------------------------ diff
    def diff(self, scope: ProjectScope, package_id: str, compare_to: str | None = None) -> dict[str, Any]:
        base_rec = self.get(scope, package_id)
        base = {r["item_id"]: r for r in self.package_items(scope, package_id) if r["item_type"] in DELIVERABLE_TYPES}
        result: dict[str, list[dict[str, Any]]] = {"added": [], "removed": [], "updated": [], "unchanged": []}

        def entry(item_id: str, **kw: Any) -> dict[str, Any]:
            return {"item_id": item_id, **kw}

        if compare_to:
            self.get(scope, compare_to)
            other = {r["item_id"]: r for r in self.package_items(scope, compare_to) if r["item_type"] in DELIVERABLE_TYPES}
            for i, r in other.items():
                if i not in base:
                    result["added"].append(entry(i, location=r["location"], tokens=r["tokens"]))
                elif base[i]["content_hash"] != r["content_hash"]:
                    result["updated"].append(entry(i, location=r["location"], tokens=r["tokens"],
                                                   previous_hash=base[i]["content_hash"][:12], hash=r["content_hash"][:12]))
                else:
                    result["unchanged"].append(entry(i, location=r["location"]))
            for i, r in base.items():
                if i not in other:
                    result["removed"].append(entry(i, location=r["location"]))
            mode = f"package {package_id} -> package {compare_to}"
        else:
            current = self.lookup(scope, list(base))
            for i, r in base.items():
                cur = current.get(i)
                if cur is None:
                    result["removed"].append(entry(i, location=r["location"], reason="no longer in the index"))
                elif cur.content_hash != r["content_hash"]:
                    result["updated"].append(entry(i, location=cur.location, tokens=cur.tokens,
                                                   previous_hash=r["content_hash"][:12], hash=cur.content_hash[:12]))
                else:
                    result["unchanged"].append(entry(i, location=r["location"]))
            mode = f"package {package_id} -> current index state"
        return {
            "package_id": package_id,
            "compared_with": compare_to or "current_state",
            "mode": mode,
            "package_created_at": iso(base_rec["created_at"]),
            "added": result["added"],
            "removed": result["removed"],
            "updated": result["updated"],
            "unchanged_count": len(result["unchanged"]),
            "unchanged": [e["item_id"] for e in result["unchanged"]],
            "changed": bool(result["added"] or result["removed"] or result["updated"]),
            "update_tokens": sum(int(e.get("tokens") or 0) for e in result["updated"] + result["added"]),
        }

    @staticmethod
    def explain_of(row: sqlite3.Row) -> dict[str, Any]:
        return jloads(row["explain_json"], {})
