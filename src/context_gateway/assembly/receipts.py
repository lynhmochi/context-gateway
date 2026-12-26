"""Context receipts and delivery tracking: what was handed to whom, at which content hash and detail level.

A receipt (package id + per-item ids/hashes/tokens + timestamp) is what lets a later request ask for incremental
context: previously delivered items with unchanged content are skipped, changed ones are re-sent as updates."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import Settings
from ..errors import InvalidInput, NotFound, SecretRejected
from ..log import get_logger
from ..security.secrets import SecretScanner, secret_warning
from ..storage.scope import ProjectScope
from ..util import iso, jdumps, jloads, now

log = get_logger("receipts")
RANK = {"reference": 1, "condensed": 2, "full": 3}  # detail level; higher = more content delivered
DELIVERABLE_TYPES = ("chunk", "memory")
_MAX_PREVIOUS = 500


def _state_change(before: str | None, after: str | None) -> dict[str, Any]:
    if before == after:
        return {}
    return {"state_changed": True, "previous_state_hash": (before or "")[:12] or None, "state_hash": (after or "")[:12] or None}


def change_notices(changes: list[tuple[str, str, str]], resent: set[str]) -> list[str]:
    """Package lines for previously delivered memories that were revoked, or changed and not re-sent. Every one is
    listed (no cap): the lines are part of the package text, so their cost is in the package's token accounting."""
    revoked = [f"{i} ({d})" for i, k, d in changes if k == "revoked"]
    changed = [f"{i} ({d})" for i, k, d in changes if k == "changed" and i not in resent]
    out = []
    if revoked:
        out.append(f"REVOKED - {len(revoked)} previously delivered memory(ies) no longer apply; disregard them: "
                   + ", ".join(revoked))
    if changed:
        out.append(f"CHANGED - {len(changed)} previously delivered memory(ies) changed status/authority/content and are "
                   "not re-sent here; re-fetch with memory_get (or memory_search with stage='chunk') before relying on them: " + ", ".join(changed))
    return out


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
    state_hash: str | None = None  # memories: fingerprint of text + version + validity/authority (see memory_state_hash)
    status: str = "active"  # memories: active | archived | superseded

    def provenance(self) -> dict[str, Any]:
        out = {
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
        if self.state_hash:
            out["state_hash"] = self.state_hash
        return out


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
    state: str | None = None  # memory state fingerprint at delivery (None: chunk, or not recorded)

    def same_content(self, current_hash: str, current_state: str | None = None) -> bool:
        """Same delivered meaning. A memory also needs the same state fingerprint: a status/authority/version change
        is a change even when the text is identical; a receipt without a recorded state is treated as changed."""
        if current_state is not None:
            if self.prefix:
                return False  # id@content-hash identifies text, not the authority of the caller's delivery
            return self.state == current_state and current_hash == self.hash
        if self.state is not None:
            return False  # current authority is unknown; do not compare a memory receipt by text alone
        return current_hash.startswith(self.hash) if self.prefix else current_hash == self.hash


@dataclass
class PreviousContext:
    items: dict[str, Prev] = field(default_factory=dict)
    packages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class ReceiptStore:
    def __init__(self, settings: Settings, secrets: SecretScanner) -> None:
        self.settings = settings
        self.secrets = secrets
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
    ) -> str | None:
        policy = self.settings.security.memory_secret_policy
        clean, count, kinds = self.secrets.scrub(
            {"task": task, "role": role, "previous_ids": previous_ids, "explain": explain, "query": query},
            policy=policy, what="context receipt",
        )
        warning = f"context receipt: {secret_warning(count, kinds, policy)}" if count else None
        if warning:
            clean["explain"] = {**clean["explain"], "warnings": [*clean["explain"].get("warnings", []), warning]}
        with scope.transaction():
            scope.insert(
                "context_receipts",
                {
                    "package_id": package_id, "task": clean["task"], "role": clean["role"], "profile": profile, "budget": budget,
                    "package_tokens": package_tokens, "token_method": token_method,
                    "previous_ids_json": jdumps(clean["previous_ids"]), "explain_json": jdumps(clean["explain"]), "created_at": created_at,
                },
            )
            scope.executemany(
                "INSERT INTO receipt_items (project_id, package_id, item_id, item_type, source_id, kind, category, "
                "representation, status, content_hash, location, tokens, score, reason, last_modified, state_hash) VALUES "
                "(:project_id, :package_id, :item_id, :item_type, :source_id, :kind, :category, :representation, "
                ":status, :content_hash, :location, :tokens, :score, :reason, :last_modified, :state_hash)",
                [{"package_id": package_id, "state_hash": None, **it} for it in items],
            )
            scope.executemany(
                "INSERT INTO retrieval_log (project_id, ts, tool, query, item_id, source_id, content_hash, score, "
                "package_id, representation) VALUES (:project_id, :ts, 'context_assemble', :query, :item_id, :source_id, "
                ":content_hash, :score, :package_id, :representation)",
                [
                    {"ts": created_at, "query": clean["query"][:500], "item_id": it["item_id"], "source_id": it["source_id"],
                     "content_hash": it["content_hash"], "score": it["score"], "package_id": package_id,
                     "representation": it["representation"]}
                    for it in items
                    if it["item_type"] in DELIVERABLE_TYPES
                ],
            )
        return warning

    def log_retrievals(
        self, scope: ProjectScope, tool: str, query: str | None, rows: list[tuple[str, str, str, float | None, str]]
    ) -> str | None:
        """rows: (item_id, source_id, content_hash, score, representation) for the items actually returned. Never
        raises - the caller's result stays usable - but a failed write is logged and returned as a warning for the
        caller to pass on, so a gap in the history is visible."""
        if not rows:
            return None
        try:
            policy = self.settings.security.memory_secret_policy
            clean, count, kinds = self.secrets.scrub(
                {"query": query or ""}, policy=policy, what="retrieval history",
            )  # scan before truncation, including secrets that straddle the stored-query limit
            t = now()
            scope.executemany(
                "INSERT INTO retrieval_log (project_id, ts, tool, query, item_id, source_id, content_hash, score, "
                "representation) VALUES (:project_id, :ts, :tool, :query, :item_id, :source_id, :content_hash, :score, "
                ":representation)",
                [
                    {"ts": t, "tool": tool, "query": clean["query"][:500], "item_id": i, "source_id": s,
                     "content_hash": h, "score": sc, "representation": rep}
                    for i, s, h, sc, rep in rows
                ],
            )
        except (sqlite3.Error, SecretRejected) as e:
            log.warning("retrieval history for %s not recorded: %s", tool, e)
            return f"retrieval history was not recorded for these {len(rows)} item(s) ({type(e).__name__}: {e})"
        return f"retrieval history: {secret_warning(count, kinds, policy)}" if count else None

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
            "SELECT ts, tool, query, score, package_id, content_hash, representation FROM retrieval_log "
            "WHERE project_id = :project_id AND item_id = :i ORDER BY id DESC LIMIT :n",
            {"i": item_id, "n": limit},
        )
        return [
            {"at": iso(r["ts"]), "tool": r["tool"], "query": r["query"], "score": r["score"],
             "package_id": r["package_id"], "content_hash": (r["content_hash"] or "")[:12],
             "representation": r["representation"]}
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
                entry = Prev(hash=r["content_hash"], rank=RANK.get(r["representation"], 1), package_id=pkg,
                             state=r["state_hash"])
                if cur is None or cur.hash != entry.hash or cur.state != entry.state or entry.rank > cur.rank:
                    out.items[r["item_id"]] = entry
        for raw in bare:
            ref, _, hp = raw.partition("@")
            if hp:
                out.items[ref] = Prev(hash=hp.lower(), rank=RANK["full"], prefix=True)
                continue
            row = scope.query_one(
                "SELECT content_hash, representation, package_id, state_hash FROM receipt_items WHERE project_id = :project_id "
                "AND item_id = :i AND item_type IN ('chunk','memory') ORDER BY id DESC LIMIT 1",
                {"i": ref},
            )
            if row is not None:
                out.items[ref] = Prev(row["content_hash"], RANK.get(row["representation"], 1), row["package_id"],
                                      state=row["state_hash"])
                continue
            info = self.lookup(scope, [ref]).get(ref)
            if info is not None:
                out.items[ref] = Prev(info.content_hash, RANK["full"], assumed=True, state=info.state_hash)
            else:
                out.warnings.append(f"previous_context_id {ref!r} is not a known package or item in this project; ignored")
        return out

    def memory_changes(self, scope: ProjectScope, previous: PreviousContext) -> list[tuple[str, str, str]]:
        """Previously delivered memories whose validity/authority/content changed since delivery, as
        (item_id, 'revoked'|'changed', detail). The recipient may still hold them as current."""
        ids = [i for i, p in previous.items.items() if i.startswith("mem_") and not p.assumed]
        if not ids:
            return []
        current = self.lookup(scope, ids)
        out: list[tuple[str, str, str]] = []
        for i in ids:
            cur, p = current.get(i), previous.items[i]
            if cur is None:
                out.append((i, "revoked", "deleted"))
            elif cur.status != "active":
                out.append((i, "revoked", cur.status))
            elif not p.same_content(cur.content_hash, cur.state_hash):
                out.append((i, "changed", f"now v{cur.extra.get('version')}, {cur.extra.get('epistemic_status')}"))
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
                elif base[i]["content_hash"] != r["content_hash"] or base[i]["state_hash"] != r["state_hash"]:
                    result["updated"].append(entry(i, location=r["location"], tokens=r["tokens"],
                                                   previous_hash=base[i]["content_hash"][:12], hash=r["content_hash"][:12],
                                                   **_state_change(base[i]["state_hash"], r["state_hash"])))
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
                elif cur.status != "active":
                    result["removed"].append(entry(i, location=cur.location, reason=f"memory is now {cur.status}; it no longer applies"))
                elif cur.content_hash != r["content_hash"] or (cur.state_hash is not None and cur.state_hash != r["state_hash"]):
                    result["updated"].append(entry(i, location=cur.location, tokens=cur.tokens,
                                                   previous_hash=r["content_hash"][:12], hash=cur.content_hash[:12],
                                                   **_state_change(r["state_hash"], cur.state_hash)))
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
