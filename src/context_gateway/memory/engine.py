"""Memory engine: persistent, versioned, project-scoped memories with protection, secret handling and conflict detection.

All SQL goes through ProjectScope, so a memory can never be read or written across projects. Nothing is physically
deleted by the public API: archive/supersede are status changes and every update keeps its previous versions."""

from __future__ import annotations

import sqlite3
from typing import Any

from ..assembly.dedup import layout_key, normalized_hash
from ..config import Settings
from ..embeddings.service import EmbeddingService
from ..errors import (
    ConflictDetected,
    InvalidInput,
    NotFound,
    ProtectedMemory,
    SecretRejected,
    VersionConflict,
)
from ..retrieval.lexical import build_fts_query
from ..retrieval.types import Candidate
from ..security.secrets import REDACTED_MARK, SecretScanner
from ..storage.scope import ProjectScope
from ..tokens.counter import TokenCounter
from ..util import content_words, iso, jdumps, jloads, new_id, now, sha256_text
from .conflicts import ConflictFinding, compare, describe
from .types import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMPORTANCE,
    EPISTEMIC,
    KINDS,
    LEVELS,
    RELATIONS,
    STATUSES,
    quality_factor,
    row_view,
)

_MAX_TITLE = 200
_MAX_TAGS = 20
_TASK_STATUSES = ("planned", "in_progress", "completed", "failed", "abandoned")
_CONFLICT_POOL = 60


def _clean_tags(tags: list[str] | None) -> list[str]:
    out: dict[str, None] = {}
    for t in tags or []:
        t = " ".join(str(t).lower().split())[:40]
        if t:
            out[t] = None
    if len(out) > _MAX_TAGS:
        raise InvalidInput(f"at most {_MAX_TAGS} tags per memory")
    return list(out)


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


class MemoryEngine:
    def __init__(self, settings: Settings, tokens: TokenCounter, secrets: SecretScanner, embeddings: EmbeddingService):
        self.settings = settings
        self.cfg = settings.memory
        self.tokens = tokens
        self.secrets = secrets
        self.embeddings = embeddings

    # ------------------------------------------------------------------ helpers
    def _row(self, scope: ProjectScope, ref: str) -> sqlite3.Row:
        r = scope.query_one("SELECT * FROM memories WHERE project_id = :project_id AND ref = :ref", {"ref": str(ref)})
        if r is None:
            raise NotFound(f"memory {ref!r} not found in project {scope.project_id!r}", hint="use memory_search or memory list to find ids")
        return r

    @staticmethod
    def _require_cas(scope: ProjectScope, ref: str, cur: sqlite3.Cursor, read_version: int) -> None:
        """Abort the enclosing transaction when another writer changed the row after it was read (compare-and-swap)."""
        if cur.rowcount == 1:
            return
        current = scope.scalar("SELECT version FROM memories WHERE project_id = :project_id AND ref = :ref", {"ref": ref})
        raise VersionConflict(
            f"memory {ref!r} was changed concurrently (read at version {read_version}, now {current}); "
            "nothing was written - re-read it and retry",
            details={"current_version": current},
        )

    def view(self, r: sqlite3.Row, *, content: bool = True) -> dict[str, Any]:
        return row_view(r, self.cfg, content=content)

    def scrub(self, fields: dict[str, Any], *, what: str = "memory") -> tuple[dict[str, Any], int, list[str]]:
        """Apply the memory secret policy to every user-supplied value that will be persisted: strings, list items, and
        mapping keys and values at any depth. A string stored under a credential-named key (password, db_password,
        api_key, ...) counts as a secret even without a recognizable token format. Pattern-based: arbitrary high-entropy
        strings are not detected. Returns (fields to store, secrets found, kinds); 'reject' raises before anything is written."""
        kinds: list[str] = []

        def text(s: str) -> str:
            found = self.secrets.find(s)
            if not found:
                return s
            kinds.extend(f.kind for f in found)
            return self.secrets.redact(s).text

        def walk(o: Any, keyed: bool = False) -> Any:
            if isinstance(o, str):
                if keyed and o.strip() and not REDACTED_MARK.fullmatch(o.strip()):
                    kinds.append("secret_field")
                    return "[REDACTED:secret_field]"
                return text(o)
            if isinstance(o, dict):
                out: dict[Any, Any] = {}
                for k, v in o.items():
                    nk = text(k) if isinstance(k, str) else k
                    while nk in out:  # two redacted keys must not overwrite each other
                        nk = f"{nk}~"
                    out[nk] = walk(v, keyed or (isinstance(k, str) and self.secrets.is_secret_key(k)))
                return out
            if isinstance(o, (list, tuple)):
                return [walk(v, keyed) for v in o]
            return o

        clean = {k: walk(v) for k, v in fields.items()}
        policy = self.settings.security.memory_secret_policy
        found = sorted(set(kinds))
        if not kinds or policy == "allow":
            return dict(fields), len(kinds), found
        if policy == "reject":
            raise SecretRejected(
                f"{what} contains {len(kinds)} apparent secret(s) ({', '.join(found)}); nothing was stored",
                hint="remove the secret, or set security.memory_secret_policy to 'redact'",
            )
        return clean, len(kinds), found

    def secret_warning(self, count: int, kinds: list[str]) -> str:
        policy = self.settings.security.memory_secret_policy
        return f"{count} apparent secret(s) ({', '.join(kinds)}) " + (
            "were redacted before storing" if policy == "redact" else "are stored as-is (policy: allow)")

    def sanitize_payload(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Apply the memory secret policy to a JSON object (e.g. a project-state patch), keys included: (clean payload, secrets found)."""
        clean, count, _ = self.scrub({"payload": payload}, what="the state patch")
        return clean["payload"], count

    @staticmethod
    def _terms(title: str, content: str) -> str:
        return " ".join(dict.fromkeys(content_words(f"{title} {content}")))

    def _fts_put(self, scope: ProjectScope, mid: int, title: str, content: str, tags: list[str]) -> None:
        scope.execute(
            "DELETE FROM memories_fts WHERE rowid IN (SELECT id FROM memories WHERE id = :mid AND project_id = :project_id)",
            {"mid": mid},
        )
        scope.execute(
            "INSERT INTO memories_fts(rowid, title, content, tags, terms) SELECT :mid, :title, :content, :tags, :terms "
            "WHERE :project_id IS NOT NULL",
            {"mid": mid, "title": title, "content": content, "tags": " ".join(tags), "terms": self._terms(title, content)},
        )

    def _write_version(self, scope: ProjectScope, r: sqlite3.Row, reason: str | None, by: str | None) -> None:
        scope.insert("memory_versions", {
            "ref": r["ref"], "version": int(r["version"]), "title": r["title"], "content": r["content"],
            "level": int(r["level"]), "kind": r["kind"], "tags_json": r["tags_json"], "metadata_json": r["metadata_json"],
            "epistemic_status": r["epistemic_status"], "confidence": float(r["confidence"]),
            "importance": float(r["importance"]), "status": r["status"], "content_hash": r["content_hash"],
            "change_reason": reason, "changed_by": by, "created_at": now(),
        })

    def _embed_store(self, scope: ProjectScope, mid: int, text: str, chash: str, batch: Any) -> None:
        self.embeddings.store(scope, "memory", [(mid, chash)], batch)

    # ------------------------------------------------------------------ conflicts
    def _detect(
        self, scope: ProjectScope, title: str, content: str, *, exclude: set[str]
    ) -> list[ConflictFinding]:
        if not self.cfg.conflict_detection:
            return []
        fts_query, _ = build_fts_query(f"{title} {content}"[:1500], max_terms=20)
        if not fts_query:
            return []
        kinds = list(self.cfg.conflict_kinds)
        marks = ",".join(f":k{i}" for i in range(len(kinds)))
        rows = scope.query(
            "SELECT m.* FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid "
            f"WHERE memories_fts MATCH :q AND m.project_id = :project_id AND m.status = 'active' AND m.kind IN ({marks}) "
            "ORDER BY bm25(memories_fts, 2.0, 1.0, 1.0, 1.0) LIMIT :lim",
            {"q": fts_query, "lim": _CONFLICT_POOL, **{f"k{i}": k for i, k in enumerate(kinds)}},
        )
        out: list[ConflictFinding] = []
        for r in rows:
            if r["ref"] in exclude:
                continue
            sim, shared, signals = compare(title, content, r["title"], r["content"], min_topic=self.cfg.conflict_topic_overlap)
            if signals:
                out.append(ConflictFinding(
                    r["ref"], r["title"], r["kind"], int(r["level"]), sim, shared, signals, describe(signals, shared)
                ))
        out.sort(key=lambda f: (-len(f.signals), -f.topic_similarity))
        return out

    def _record_conflicts(self, scope: ProjectScope, ref: str, findings: list[ConflictFinding]) -> list[dict[str, Any]]:
        recorded: list[dict[str, Any]] = []
        for f in findings:
            a, b = _pair(ref, f.other_ref)
            scope.execute(
                "INSERT INTO memory_conflicts(project_id, ref_a, ref_b, kind, reason, signals_json, status, created_at) "
                "VALUES (:project_id, :a, :b, 'contradiction', :reason, :sig, 'open', :t) "
                "ON CONFLICT(project_id, ref_a, ref_b) DO UPDATE SET reason = excluded.reason, signals_json = excluded.signals_json, "
                "status = 'open', resolution = NULL, resolved_at = NULL WHERE memory_conflicts.status = 'resolved'",
                {"a": a, "b": b, "reason": f.reason, "sig": jdumps(f.signals), "t": now()},
            )
            row = scope.query_one(f"{self._CONFLICT_SELECT}WHERE c.project_id = :project_id AND c.ref_a = :a AND c.ref_b = :b", {"a": a, "b": b})
            if row is None or row["status"] == "dismissed":
                continue  # a human already decided this pair is not a real conflict
            recorded.append({**f.as_dict(), **self._conflict_view(row)})
        return recorded

    def _resolve_conflicts(self, scope: ProjectScope, ref: str, resolution: str, *, other: str | None = None, status: str = "resolved") -> int:
        sql = (
            "UPDATE memory_conflicts SET status = :st, resolution = :res, resolved_at = :t "
            "WHERE project_id = :project_id AND status = 'open' AND (ref_a = :r OR ref_b = :r)"
        )
        params: dict[str, Any] = {"st": status, "res": resolution, "t": now(), "r": ref}
        if other:
            sql += " AND (ref_a = :o OR ref_b = :o)"
            params["o"] = other
        return scope.execute(sql, params).rowcount

    def _conflict_view(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "conflict_id": int(r["id"]), "memory_a": r["ref_a"], "memory_b": r["ref_b"],
            "title_a": r["title_a"], "title_b": r["title_b"], "status": r["status"], "kind": r["kind"],
            "reason": r["reason"], "signals": jloads(r["signals_json"], []), "resolution": r["resolution"],
            "created_at": iso(r["created_at"]), "resolved_at": iso(r["resolved_at"]),
        }

    _CONFLICT_SELECT = (
        "SELECT c.*, a.title AS title_a, b.title AS title_b FROM memory_conflicts c "
        "LEFT JOIN memories a ON a.project_id = c.project_id AND a.ref = c.ref_a "
        "LEFT JOIN memories b ON b.project_id = c.project_id AND b.ref = c.ref_b "
    )

    def list_conflicts(self, scope: ProjectScope, *, status: str = "open", ref: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        where = "WHERE c.project_id = :project_id"
        params: dict[str, Any] = {"lim": max(1, min(limit, 200))}
        if status != "all":
            where += " AND c.status = :st"
            params["st"] = status
        if ref:
            where += " AND (c.ref_a = :r OR c.ref_b = :r)"
            params["r"] = ref
        rows = scope.query(f"{self._CONFLICT_SELECT}{where} ORDER BY c.created_at DESC LIMIT :lim", params)
        return [self._conflict_view(r) for r in rows]

    def open_conflicts_among(self, scope: ProjectScope, refs: list[str]) -> list[dict[str, Any]]:
        """Open conflicts where BOTH sides are in `refs` (used by assembly to warn about contradictory inclusions)."""
        if len(refs) < 2:
            return []
        marks = ",".join(f":r{i}" for i in range(len(refs)))
        params = {f"r{i}": r for i, r in enumerate(refs)}
        rows = scope.query(
            f"{self._CONFLICT_SELECT}WHERE c.project_id = :project_id AND c.status = 'open' "
            f"AND c.ref_a IN ({marks}) AND c.ref_b IN ({marks})",
            params,
        )
        return [self._conflict_view(r) for r in rows]

    def check_conflicts(self, scope: ProjectScope, title: str, content: str, *, exclude_ref: str | None = None) -> list[dict[str, Any]]:
        """Dry run: which active memories would a statement with this title/content conflict with? Writes nothing."""
        title, content = (title or "").strip(), (content or "").strip()
        if not content:
            raise InvalidInput("content must not be empty")
        return [f.as_dict() for f in self._detect(scope, title, content, exclude={exclude_ref} if exclude_ref else set())]

    def resolve_conflict(
        self, scope: ProjectScope, conflict_id: int, *, action: str, resolution: str | None = None,
        keep: str | None = None, by: str | None = None,
    ) -> dict[str, Any]:
        r = scope.query_one(f"{self._CONFLICT_SELECT}WHERE c.project_id = :project_id AND c.id = :cid", {"cid": int(conflict_id)})
        if r is None:
            raise NotFound(f"conflict {conflict_id} not found in project {scope.project_id!r}")
        if r["status"] != "open":
            raise InvalidInput(f"conflict {conflict_id} is already {r['status']}")
        clean, _, _ = self.scrub({"resolution": resolution, "by": by})
        resolution, by = clean["resolution"], clean["by"]
        a, b = r["ref_a"], r["ref_b"]
        with scope.transaction():
            if action == "dismiss":
                scope.execute(
                    "UPDATE memory_conflicts SET status = 'dismissed', resolution = :res, resolved_at = :t "
                    "WHERE project_id = :project_id AND id = :cid",
                    {"res": resolution or "dismissed: not a real conflict", "t": now(), "cid": int(conflict_id)},
                )
            elif action == "resolve":
                if keep:
                    if keep not in (a, b):
                        raise InvalidInput(f"keep must be one of {a} or {b}")
                    loser = b if keep == a else a
                    self._supersede(scope, loser, keep, reason=resolution or f"conflict {conflict_id} resolved in favour of {keep}", by=by)
                scope.execute(
                    "UPDATE memory_conflicts SET status = 'resolved', resolution = :res, resolved_at = :t "
                    "WHERE project_id = :project_id AND id = :cid",
                    {"res": resolution or (f"kept {keep}" if keep else "resolved"), "t": now(), "cid": int(conflict_id)},
                )
            else:
                raise InvalidInput("action must be 'dismiss' or 'resolve'")
            scope.bump_data_version()
        row = scope.query_one(f"{self._CONFLICT_SELECT}WHERE c.project_id = :project_id AND c.id = :cid", {"cid": int(conflict_id)})
        assert row is not None
        return self._conflict_view(row)

    # ------------------------------------------------------------------ create
    def create(
        self, scope: ProjectScope, *, title: str, content: str, level: int = 1, kind: str = "note",
        tags: list[str] | None = None, metadata: dict[str, Any] | None = None, epistemic_status: str | None = None,
        confidence: float | None = None, importance: float | None = None, protected: bool | None = None,
        source_type: str | None = None, source_uri: str | None = None, source_id: str | None = None,
        author: str | None = None, parent: str | None = None, supersedes: str | None = None,
        links: list[dict[str, str]] | None = None, dedupe: bool = True, on_conflict: str = "flag",
    ) -> dict[str, Any]:
        title, content = (title or "").strip(), (content or "").strip()
        if not title or len(title) > _MAX_TITLE:
            raise InvalidInput(f"title is required and limited to {_MAX_TITLE} characters")
        if not content:
            raise InvalidInput("content must not be empty")
        if len(content) > self.cfg.max_content_chars:
            raise InvalidInput(
                f"content is limited to {self.cfg.max_content_chars} characters", hint="store a summary, or split it into several memories",
            )
        if level not in LEVELS:
            raise InvalidInput(f"level must be one of {sorted(LEVELS)} ({', '.join(f'{k}={v}' for k, v in LEVELS.items())})")
        kind = (kind or "note").strip().lower()
        if kind not in KINDS:
            raise InvalidInput(f"unknown kind {kind!r}", hint=f"use one of: {', '.join(sorted(KINDS))}")
        epistemic = epistemic_status or ("user_provided" if author == "user" else "inferred")
        if epistemic not in EPISTEMIC:
            raise InvalidInput(f"epistemic_status must be one of {', '.join(EPISTEMIC)}")
        if on_conflict not in ("flag", "reject", "ignore"):
            raise InvalidInput("on_conflict must be 'flag', 'reject' or 'ignore'")
        conf = DEFAULT_CONFIDENCE[epistemic] if confidence is None else confidence
        imp = DEFAULT_IMPORTANCE.get(kind, 0.5) if importance is None else importance
        if not (0.0 <= conf <= 1.0) or not (0.0 <= imp <= 1.0):
            raise InvalidInput("confidence and importance must be between 0 and 1")
        tag_list = _clean_tags(tags)
        meta = dict(metadata or {})
        if len(jdumps(meta)) > 8000:
            raise InvalidInput("metadata is limited to 8000 characters")
        clean, nsecret, skinds = self.scrub({
            "title": title, "content": content, "metadata": meta, "tags": list(tags or []), "source_type": source_type,
            "source_uri": source_uri, "source_id": source_id, "author": author, "links": list(links or []),
        })
        title, content, meta, links = clean["title"], clean["content"], clean["metadata"], clean["links"]
        source_type, source_uri, source_id, author = clean["source_type"], clean["source_uri"], clean["source_id"], clean["author"]
        tag_list = _clean_tags(clean["tags"])
        warnings: list[str] = [self.secret_warning(nsecret, skinds)] if nsecret else []
        is_protected = (kind in self.cfg.protected_kinds and level >= self.cfg.protected_min_level) if protected is None else protected

        text = f"{title}\n{content}"
        nh = normalized_hash(text)
        if dedupe:
            matches = scope.query(
                "SELECT * FROM memories WHERE project_id = :project_id AND normalized_hash = :nh AND status = 'active' ORDER BY id",
                {"nh": nh},
            )
            layout = layout_key(text)
            existing = next((r for r in matches if layout_key(f"{r['title']}\n{r['content']}") == layout), None)
            if existing is not None:
                return {
                    "memory": self.view(existing), "created": False, "deduplicated": True, "conflicts": [],
                    "superseded": None, "warnings": [*warnings, "an identical active memory already exists; nothing was written"],
                }

        target = self._row(scope, supersedes) if supersedes else None
        if target is not None and target["status"] == "archived":
            raise InvalidInput(f"memory {supersedes!r} is archived; restore it first or link instead of superseding")
        findings: list[ConflictFinding] = []
        if on_conflict != "ignore" and kind in self.cfg.conflict_kinds:
            findings = self._detect(scope, title, content, exclude={supersedes} if supersedes else set())
            if findings and on_conflict == "reject":
                raise ConflictDetected(
                    f"this memory appears to conflict with {len(findings)} existing memory(ies); nothing was stored",
                    hint="resolve it: pass supersedes=<memory_id> to replace the old one, or use on_conflict='flag' to store both and record the conflict",
                    details={"conflicts": [f.as_dict() for f in findings]},
                )

        chash = sha256_text(text)
        batch = self.embeddings.embed(scope, [(chash, text)])
        if batch.warning:
            warnings.append(batch.warning)
        ref = new_id("mem")
        t = now()
        with scope.transaction():
            mid = scope.insert("memories", {
                "ref": ref, "level": level, "kind": kind, "title": title, "content": content,
                "tags_json": jdumps(tag_list), "metadata_json": jdumps(meta), "epistemic_status": epistemic,
                "confidence": conf, "importance": imp, "protected": int(is_protected), "status": "active", "version": 1,
                "source_type": source_type, "source_uri": source_uri, "source_id": source_id, "parent_ref": parent,
                "author": author, "content_hash": chash, "normalized_hash": nh, "token_count": self.tokens.count(text),
                "secret_count": nsecret, "created_at": t, "updated_at": t,
                "last_verified_at": t if epistemic == "verified" else None,
            })
            self._fts_put(scope, mid, title, content, tag_list)
            self._embed_store(scope, mid, text, chash, batch)
            self._write_version(scope, self._row(scope, ref), "created", author)
            recorded = self._record_conflicts(scope, ref, findings)
            if target is not None:
                self._supersede(scope, target["ref"], ref, reason=f"superseded by {ref}", by=author)
            for ln in ([{"to": parent, "relation": "derived_from"}] if parent else []) + list(links or []):
                self._add_link(scope, ref, str(ln.get("to", "")), str(ln.get("relation", "related_to")), ln.get("note"))
            scope.bump_data_version()
        if recorded:
            warnings.append(f"{len(recorded)} possible conflict(s) recorded; both memories stay active until resolved (memory_conflicts)")
        return {
            "memory": self.view(self._row(scope, ref)), "created": True, "deduplicated": False, "conflicts": recorded,
            "superseded": supersedes, "warnings": warnings,
        }

    # ------------------------------------------------------------------ links / supersede
    def _supersede(self, scope: ProjectScope, old: str, new: str, *, reason: str, by: str | None) -> None:
        if old == new:
            raise InvalidInput("a memory cannot supersede itself")
        old_row = self._row(scope, old)
        self._row(scope, new)
        if old_row["status"] != "superseded":
            scope.execute(
                "UPDATE memories SET status = 'superseded', version = version + 1, updated_at = :t "
                "WHERE project_id = :project_id AND ref = :ref",
                {"t": now(), "ref": old},
            )
            self._write_version(scope, self._row(scope, old), reason, by)
        self._add_link(scope, new, old, "supersedes", reason, _internal=True)
        self._resolve_conflicts(scope, old, f"superseded by {new}")

    def _add_link(self, scope: ProjectScope, frm: str, to: str, relation: str, note: str | None, *, _internal: bool = False) -> bool:
        if relation not in RELATIONS:
            raise InvalidInput(f"relation must be one of {', '.join(RELATIONS)}")
        if not to or frm == to:
            raise InvalidInput("a link needs two different memory ids")
        self._row(scope, frm)
        self._row(scope, to)
        cur = scope.execute(
            "INSERT OR IGNORE INTO memory_links(project_id, from_ref, to_ref, relation, note, created_at) "
            "VALUES (:project_id, :f, :t, :rel, :note, :now)",
            {"f": frm, "t": to, "rel": relation, "note": (note or None) and str(note)[:300], "now": now()},
        )
        added = cur.rowcount > 0
        if not _internal:
            if relation == "supersedes":
                self._supersede(scope, to, frm, reason=note or f"superseded by {frm}", by=None)
            elif relation == "resolves":
                self._resolve_conflicts(scope, frm, f"resolved by {frm}", other=to)
            elif relation == "contradicts":
                a, b = _pair(frm, to)
                scope.execute(
                    "INSERT OR IGNORE INTO memory_conflicts(project_id, ref_a, ref_b, kind, reason, signals_json, status, created_at) "
                    "VALUES (:project_id, :a, :b, 'declared', :reason, '[]', 'open', :t)",
                    {"a": a, "b": b, "reason": note or "declared as contradicting", "t": now()},
                )
        return added

    def link(self, scope: ProjectScope, frm: str, to: str, relation: str, *, note: str | None = None, remove: bool = False) -> dict[str, Any]:
        note = self.scrub({"note": note})[0]["note"]
        with scope.transaction():
            if remove:
                self._row(scope, frm)
                self._row(scope, to)
                n = scope.execute(
                    "DELETE FROM memory_links WHERE project_id = :project_id AND from_ref = :f AND to_ref = :t AND relation = :rel",
                    {"f": frm, "t": to, "rel": relation},
                ).rowcount
                if n and relation == "supersedes":
                    still = scope.scalar(
                        "SELECT COUNT(*) FROM memory_links WHERE project_id = :project_id AND to_ref = :t AND relation = 'supersedes'",
                        {"t": to}, default=0,
                    )
                    if not still:
                        scope.execute(
                            "UPDATE memories SET status = 'active', version = version + 1, updated_at = :now "
                            "WHERE project_id = :project_id AND ref = :t AND status = 'superseded'",
                            {"t": to, "now": now()},
                        )
                        self._write_version(scope, self._row(scope, to), f"supersedes link from {frm} removed", None)
                scope.bump_data_version()
                return {"from": frm, "to": to, "relation": relation, "removed": bool(n)}
            added = self._add_link(scope, frm, to, relation, note)
            scope.bump_data_version()
        return {"from": frm, "to": to, "relation": relation, "added": added}

    def _links(self, scope: ProjectScope, ref: str) -> dict[str, list[dict[str, Any]]]:
        out_rows = scope.query(
            "SELECT l.to_ref AS other, l.relation, l.note, m.title, m.status FROM memory_links l "
            "LEFT JOIN memories m ON m.project_id = l.project_id AND m.ref = l.to_ref "
            "WHERE l.project_id = :project_id AND l.from_ref = :r ORDER BY l.id", {"r": ref},
        )
        in_rows = scope.query(
            "SELECT l.from_ref AS other, l.relation, l.note, m.title, m.status FROM memory_links l "
            "LEFT JOIN memories m ON m.project_id = l.project_id AND m.ref = l.from_ref "
            "WHERE l.project_id = :project_id AND l.to_ref = :r ORDER BY l.id", {"r": ref},
        )
        shape = lambda rows: [{"memory_id": r["other"], "relation": r["relation"], "title": r["title"], "status": r["status"], "note": r["note"]} for r in rows]  # noqa: E731
        return {"outgoing": shape(out_rows), "incoming": shape(in_rows)}

    # ------------------------------------------------------------------ read
    def get(self, scope: ProjectScope, ref: str, *, include_history: bool = False, version: int | None = None) -> dict[str, Any]:
        r = self._row(scope, ref)
        out = self.view(r)
        if version is not None and version != int(r["version"]):
            v = scope.query_one(
                "SELECT * FROM memory_versions WHERE project_id = :project_id AND ref = :ref AND version = :v ORDER BY id DESC LIMIT 1",
                {"ref": ref, "v": int(version)},
            )
            if v is None:
                raise NotFound(f"memory {ref!r} has no version {version}")
            out = self._version_view(r, v)
        out["links"] = self._links(scope, ref)
        out["open_conflicts"] = self.list_conflicts(scope, status="open", ref=ref, limit=20)
        if include_history:
            rows = scope.query(
                "SELECT version, change_reason, changed_by, created_at, content_hash, status FROM memory_versions "
                "WHERE project_id = :project_id AND ref = :ref ORDER BY id", {"ref": ref},
            )
            out["history"] = [
                {"version": int(h["version"]), "change_reason": h["change_reason"], "changed_by": h["changed_by"],
                 "at": iso(h["created_at"]), "status": h["status"], "content_hash": h["content_hash"][:16]}
                for h in rows
            ]
        return out

    _UNRECORDED_AT_VERSION = ("protected", "source_type", "source_uri", "source_id", "author", "last_verified_at", "stale")

    def _version_view(self, r: sqlite3.Row, v: sqlite3.Row) -> dict[str, Any]:
        """A historical version built only from its snapshot, so hash and authority match the text shown."""
        text = f"{v['title']}\n{v['content']}"
        return {
            "memory_id": r["ref"], "version": int(v["version"]), "viewing_version": int(v["version"]),
            "current_version": int(r["version"]), "level": int(v["level"]), "level_name": LEVELS.get(int(v["level"]), "?"),
            "kind": v["kind"], "title": v["title"], "tags": jloads(v["tags_json"], []), "metadata": jloads(v["metadata_json"], {}),
            "epistemic_status": v["epistemic_status"], "confidence": round(float(v["confidence"]), 3),
            "importance": round(float(v["importance"]), 3), "status": v["status"], "status_at_version": v["status"],
            "token_count": self.tokens.count(text), "content_hash": v["content_hash"][:16], "recorded_at": iso(v["created_at"]),
            "change_reason": v["change_reason"], "changed_by": v["changed_by"], "content": v["content"],
            "not_recorded_at_version": list(self._UNRECORDED_AT_VERSION),
            "note": f"showing historical version {int(v['version'])} from its snapshot; the current version is {int(r['version'])}",
        }

    def list(
        self, scope: ProjectScope, *, levels: list[int] | None = None, kinds: list[str] | None = None,
        tags: list[str] | None = None, status: str = "active", limit: int = 50, offset: int = 0, query: str | None = None,
    ) -> dict[str, Any]:
        if status not in (*STATUSES, "all"):
            raise InvalidInput(f"status must be one of {', '.join((*STATUSES, 'all'))}")
        where = ["m.project_id = :project_id"]
        params: dict[str, Any] = {}
        if status != "all":
            where.append("m.status = :st")
            params["st"] = status
        if levels:
            where.append(f"m.level IN ({','.join(f':l{i}' for i in range(len(levels)))})")
            params.update({f"l{i}": int(v) for i, v in enumerate(levels)})
        if kinds:
            where.append(f"m.kind IN ({','.join(f':k{i}' for i in range(len(kinds)))})")
            params.update({f"k{i}": v for i, v in enumerate(kinds)})
        for i, tg in enumerate(_clean_tags(tags)):
            where.append(f"m.tags_json LIKE :t{i} ESCAPE '\\'")
            params[f"t{i}"] = '%"' + tg.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + '"%'
        if query:
            where.append("(m.title LIKE :q ESCAPE '\\' OR m.content LIKE :q ESCAPE '\\')")
            params["q"] = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        clause = " AND ".join(where)
        total = int(scope.scalar(f"SELECT COUNT(*) FROM memories m WHERE {clause}", params, default=0))
        rows = scope.query(
            f"SELECT m.* FROM memories m WHERE {clause} ORDER BY m.level, m.updated_at DESC LIMIT :lim OFFSET :off",
            {**params, "lim": max(1, min(limit, 500)), "off": max(0, offset)},
        )
        return {"total": total, "count": len(rows), "offset": offset, "memories": [self.view(r, content=False) for r in rows]}

    def counts(self, scope: ProjectScope) -> dict[str, Any]:
        by_level = {int(r["level"]): int(r["n"]) for r in scope.query(
            "SELECT level, COUNT(*) AS n FROM memories WHERE project_id = :project_id AND status = 'active' GROUP BY level")}
        by_status = {r["status"]: int(r["n"]) for r in scope.query(
            "SELECT status, COUNT(*) AS n FROM memories WHERE project_id = :project_id GROUP BY status")}
        decisions = int(scope.scalar(
            "SELECT COUNT(*) FROM memories WHERE project_id = :project_id AND kind = 'decision' AND status = 'active'", default=0))
        return {
            "active": by_status.get("active", 0), "archived": by_status.get("archived", 0), "superseded": by_status.get("superseded", 0),
            "by_level": {f"L{k}": by_level.get(k, 0) for k in LEVELS}, "active_decisions": decisions,
            "open_conflicts": int(scope.scalar(
                "SELECT COUNT(*) FROM memory_conflicts WHERE project_id = :project_id AND status = 'open'", default=0)),
        }

    # ------------------------------------------------------------------ update / archive
    def update(
        self, scope: ProjectScope, ref: str, *, title: str | None = None, content: str | None = None, kind: str | None = None,
        level: int | None = None, tags: list[str] | None = None, metadata: dict[str, Any] | None = None,
        epistemic_status: str | None = None, confidence: float | None = None, importance: float | None = None,
        protected: bool | None = None, verify: bool = False, change_reason: str | None = None, changed_by: str | None = None,
        expected_version: int | None = None, on_conflict: str = "flag",
    ) -> dict[str, Any]:
        r = self._row(scope, ref)
        if expected_version is not None and int(r["version"]) != expected_version:
            raise VersionConflict(
                f"memory {ref!r} is at version {int(r['version'])}, not {expected_version}; re-read it and retry",
                details={"current_version": int(r["version"])},
            )
        if r["status"] != "active":
            raise InvalidInput(f"memory {ref!r} is {r['status']}; restore it with memory_archive(restore=true) before editing")
        if on_conflict not in ("flag", "reject", "ignore"):
            raise InvalidInput("on_conflict must be 'flag', 'reject' or 'ignore'")
        new_title = (title.strip() if title is not None else r["title"])
        new_content = (content.strip() if content is not None else r["content"])
        new_kind = (kind or r["kind"]).strip().lower()
        new_level = r["level"] if level is None else level
        if not new_title or len(new_title) > _MAX_TITLE or not new_content:
            raise InvalidInput(f"title (<= {_MAX_TITLE} chars) and content must not be empty")
        if len(new_content) > self.cfg.max_content_chars:
            raise InvalidInput(f"content is limited to {self.cfg.max_content_chars} characters")
        if new_kind not in KINDS:
            raise InvalidInput(f"unknown kind {new_kind!r}", hint=f"use one of: {', '.join(sorted(KINDS))}")
        if new_level not in LEVELS:
            raise InvalidInput(f"level must be one of {sorted(LEVELS)}")
        epi = epistemic_status or r["epistemic_status"]
        if epi not in EPISTEMIC:
            raise InvalidInput(f"epistemic_status must be one of {', '.join(EPISTEMIC)}")
        conf = float(r["confidence"]) if confidence is None else confidence
        imp = float(r["importance"]) if importance is None else importance
        if not (0.0 <= conf <= 1.0) or not (0.0 <= imp <= 1.0):
            raise InvalidInput("confidence and importance must be between 0 and 1")

        meta = jloads(r["metadata_json"], {})
        for k, v in (metadata or {}).items():
            if v is None:
                meta.pop(k, None)
            else:
                meta[k] = v
        tag_list = _clean_tags(tags) if tags is not None else jloads(r["tags_json"], [])
        clean, nsecret, skinds = self.scrub({
            "title": new_title, "content": new_content, "metadata": meta, "tags": list(tags) if tags is not None else None,
            "change_reason": change_reason, "changed_by": changed_by,
        })
        new_title, new_content, meta, change_reason, changed_by = (
            clean["title"], clean["content"], clean["metadata"], clean["change_reason"], clean["changed_by"])
        if tags is not None:
            tag_list = _clean_tags(clean["tags"])

        substantive = (new_title, new_content, new_kind, int(new_level)) != (r["title"], r["content"], r["kind"], int(r["level"]))
        if bool(r["protected"]) and (substantive or protected is False) and not (change_reason or "").strip():
            raise ProtectedMemory(
                f"memory {ref!r} is protected ({r['kind']}, level {int(r['level'])}); changing it requires change_reason",
                hint="pass change_reason explaining why; the previous version is preserved. To replace it with a new decision use supersedes.",
            )
        new_protected = bool(r["protected"]) if protected is None else protected
        changed = substantive or bool(verify) or any([
            epi != r["epistemic_status"], abs(conf - float(r["confidence"])) > 1e-9, abs(imp - float(r["importance"])) > 1e-9,
            new_protected != bool(r["protected"]), tag_list != jloads(r["tags_json"], []), jdumps(meta) != r["metadata_json"],
        ])
        warnings: list[str] = []
        if not changed:
            return {"memory": self.view(r), "changed": False, "conflicts": [], "warnings": ["nothing to change"]}
        if nsecret:
            warnings.append(self.secret_warning(nsecret, skinds))

        findings: list[ConflictFinding] = []
        if substantive and on_conflict != "ignore" and new_kind in self.cfg.conflict_kinds:
            findings = self._detect(scope, new_title, new_content, exclude={ref})
            if findings and on_conflict == "reject":
                raise ConflictDetected(
                    f"the updated text appears to conflict with {len(findings)} existing memory(ies); nothing was changed",
                    hint="use supersedes via memory_create/project_record_decision, or on_conflict='flag'",
                    details={"conflicts": [f.as_dict() for f in findings]},
                )
        text = f"{new_title}\n{new_content}"
        chash = sha256_text(text)
        batch = self.embeddings.embed(scope, [(chash, text)]) if substantive else None
        if batch is not None and batch.warning:
            warnings.append(batch.warning)
        t = now()
        recorded: list[dict[str, Any]] = []
        with scope.transaction():
            cur = scope.execute(
                "UPDATE memories SET title = :title, content = :content, kind = :kind, level = :level, tags_json = :tags, "
                "metadata_json = :meta, epistemic_status = :epi, confidence = :conf, importance = :imp, protected = :prot, "
                "content_hash = :ch, normalized_hash = :nh, token_count = :tc, secret_count = :sc, version = version + 1, "
                "updated_at = :t, last_verified_at = :ver "
                "WHERE project_id = :project_id AND ref = :ref AND version = :v0 AND status = 'active'",
                {"title": new_title, "content": new_content, "kind": new_kind, "level": int(new_level), "tags": jdumps(tag_list),
                 "meta": jdumps(meta), "epi": epi, "conf": conf, "imp": imp, "prot": int(new_protected), "ch": chash,
                 "nh": normalized_hash(text), "tc": self.tokens.count(text), "sc": nsecret, "t": t, "ref": ref,
                 "v0": int(r["version"]),
                 "ver": t if (verify or (epi == "verified" and epi != r["epistemic_status"])) else r["last_verified_at"]},
            )
            self._require_cas(scope, ref, cur, int(r["version"]))
            row = self._row(scope, ref)
            self._fts_put(scope, int(row["id"]), new_title, new_content, tag_list)
            if substantive and batch is not None:
                self._embed_store(scope, int(row["id"]), text, chash, batch)
            self._write_version(scope, row, (change_reason or ("verified" if verify else "updated")).strip(), changed_by)
            if substantive:
                still = {f.other_ref for f in findings}
                for old in self.list_conflicts(scope, status="open", ref=ref, limit=200):
                    other = old["memory_b"] if old["memory_a"] == ref else old["memory_a"]
                    if other not in still and old["kind"] != "declared":
                        self._resolve_conflicts(scope, ref, f"no longer detected after update to v{int(row['version'])}", other=other)
                recorded = self._record_conflicts(scope, ref, findings)
            scope.bump_data_version()
        if recorded:
            warnings.append(f"{len(recorded)} possible conflict(s) recorded; resolve them with memory_conflicts")
        return {"memory": self.view(self._row(scope, ref)), "changed": True, "conflicts": recorded, "warnings": warnings}

    def archive(
        self, scope: ProjectScope, ref: str, *, reason: str | None = None, restore: bool = False, by: str | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        r = self._row(scope, ref)
        if expected_version is not None and int(r["version"]) != expected_version:
            raise VersionConflict(f"memory {ref!r} is at version {int(r['version'])}, not {expected_version}",
                                  details={"current_version": int(r["version"])})
        clean, nsecret, skinds = self.scrub({"reason": reason, "by": by})
        reason, by = clean["reason"], clean["by"]
        warnings: list[str] = [self.secret_warning(nsecret, skinds)] if nsecret else []
        if restore:
            if r["status"] == "active":
                return {"memory": self.view(r, content=False), "changed": False, "warnings": ["memory is already active"], "conflicts": []}
            if r["status"] == "superseded":
                warnings.append("restored a superseded memory; its superseding memory is still active, so they may conflict")
            findings = self._detect(scope, r["title"], r["content"], exclude={ref}) if r["kind"] in self.cfg.conflict_kinds else []
            with scope.transaction():
                cur = scope.execute(
                    "UPDATE memories SET status = 'active', archived_at = NULL, version = version + 1, updated_at = :t "
                    "WHERE project_id = :project_id AND ref = :ref AND version = :v0", {"t": now(), "ref": ref, "v0": int(r["version"])},
                )
                self._require_cas(scope, ref, cur, int(r["version"]))
                self._write_version(scope, self._row(scope, ref), (reason or "restored"), by)
                recorded = self._record_conflicts(scope, ref, findings)
                scope.bump_data_version()
            if recorded:
                warnings.append(f"{len(recorded)} possible conflict(s) recorded after restoring")
            return {"memory": self.view(self._row(scope, ref), content=False), "changed": True, "conflicts": recorded, "warnings": warnings}
        if r["status"] == "archived":
            return {"memory": self.view(r, content=False), "changed": False, "warnings": ["memory is already archived"], "conflicts": []}
        if bool(r["protected"]) and not (reason or "").strip():
            raise ProtectedMemory(
                f"memory {ref!r} is protected ({r['kind']}); archiving it requires a reason",
                hint="pass reason; it stays recoverable (memory_archive with restore=true) and its history is kept",
            )
        with scope.transaction():
            cur = scope.execute(
                "UPDATE memories SET status = 'archived', archived_at = :t, version = version + 1, updated_at = :t "
                "WHERE project_id = :project_id AND ref = :ref AND version = :v0", {"t": now(), "ref": ref, "v0": int(r["version"])},
            )
            self._require_cas(scope, ref, cur, int(r["version"]))
            self._write_version(scope, self._row(scope, ref), (reason or "archived"), by)
            resolved = self._resolve_conflicts(scope, ref, "memory archived")
            scope.bump_data_version()
        if resolved:
            warnings.append(f"{resolved} open conflict(s) involving this memory were closed because it is no longer active")
        return {"memory": self.view(self._row(scope, ref), content=False), "changed": True, "conflicts": [], "warnings": warnings}

    # ------------------------------------------------------------------ retrieval support
    def load_candidates(self, scope: ProjectScope, refs: list[str]) -> list[Candidate]:
        from .source import row_to_candidate

        if not refs:
            return []
        marks = ",".join(f":r{i}" for i in range(len(refs)))
        rows = scope.query(
            f"SELECT * FROM memories WHERE project_id = :project_id AND ref IN ({marks})", {f"r{i}": r for i, r in enumerate(refs)}
        )
        by_ref = {}
        for r in rows:
            c = row_to_candidate(r, self.cfg)
            c.score = 1.0
            c.reasons = ["requested explicitly by memory id"]
            by_ref[c.item_id] = c
        return [by_ref[r] for r in refs if r in by_ref]

    def backfill_embeddings(self, scope: ProjectScope, limit: int = 2000) -> int:
        ok, _ = self.embeddings.availability()
        if not ok:
            return 0
        mk = self.embeddings.provider.model_key
        rows = scope.query(
            "SELECT m.id, m.content_hash, m.title, m.content FROM memories m WHERE m.project_id = :project_id AND NOT EXISTS "
            "(SELECT 1 FROM vectors v WHERE v.project_id = :project_id AND v.owner_type = 'memory' AND v.owner_id = m.id "
            "AND v.model_key = :mk) LIMIT :lim", {"mk": mk, "lim": limit},
        )
        if not rows:
            return 0
        batch = self.embeddings.embed(scope, [(r["content_hash"], f"{r['title']}\n{r['content']}") for r in rows])
        if not batch.vectors:
            return 0
        with scope.transaction():
            self.embeddings.store(scope, "memory", [(int(r["id"]), r["content_hash"]) for r in rows], batch)
            scope.bump_data_version()
        return len(batch.vectors)

    # ------------------------------------------------------------------ tasks
    def _task_view(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": r["ref"], "title": r["title"], "status": r["status"], "summary": r["summary"], "outcome": r["outcome"],
            "memory_ids": jloads(r["memory_refs_json"], []), "files": jloads(r["files_json"], []), "agent": r["agent"],
            "created_at": iso(r["created_at"]), "updated_at": iso(r["updated_at"]), "completed_at": iso(r["completed_at"]),
        }

    def upsert_task(
        self, scope: ProjectScope, *, task_id: str | None = None, title: str | None = None, status: str | None = None,
        summary: str | None = None, outcome: str | None = None, memory_ids: list[str] | None = None,
        files: list[str] | None = None, agent: str | None = None,
    ) -> dict[str, Any]:
        if status is not None and status not in _TASK_STATUSES:
            raise InvalidInput(f"task status must be one of {', '.join(_TASK_STATUSES)}")
        existing = scope.query_one("SELECT * FROM tasks WHERE project_id = :project_id AND ref = :ref", {"ref": task_id}) if task_id else None
        if existing is None and not (title or "").strip():
            raise InvalidInput("a new task needs a title" if not task_id else f"task {task_id!r} not found; give a title to create it")
        clean, nsecret, skinds = self.scrub(
            {"title": title and title.strip(), "summary": summary, "outcome": outcome, "memory_ids": memory_ids,
             "files": files, "agent": agent}, what="the task")
        title_c, summary_c, outcome_c = clean["title"], clean["summary"], clean["outcome"]
        memory_ids, files, agent = clean["memory_ids"], clean["files"], clean["agent"]
        t = now()
        completed = status in ("completed", "failed", "abandoned")
        warnings: list[str] = [self.secret_warning(nsecret, skinds)] if nsecret else []
        with scope.transaction():
            if existing is None:
                ref = task_id or new_id("task")
                scope.insert("tasks", {
                    "ref": ref, "title": title_c, "status": status or "planned", "summary": summary_c, "outcome": outcome_c,
                    "memory_refs_json": jdumps(memory_ids or []), "files_json": jdumps((files or [])[:100]), "agent": agent,
                    "created_at": t, "updated_at": t, "completed_at": t if completed else None,
                })
            else:
                ref = existing["ref"]
                refs = jloads(existing["memory_refs_json"], [])
                for m in memory_ids or []:
                    if m not in refs:
                        refs.append(m)
                fl = jloads(existing["files_json"], [])
                for f in files or []:
                    if f not in fl:
                        fl.append(f)
                scope.execute(
                    "UPDATE tasks SET title = :title, status = :st, summary = :sum, outcome = :out, memory_refs_json = :mr, "
                    "files_json = :fl, agent = :ag, updated_at = :t, completed_at = :ct WHERE project_id = :project_id AND ref = :ref",
                    {"title": title_c or existing["title"], "st": status or existing["status"],
                     "sum": summary_c if summary_c is not None else existing["summary"],
                     "out": outcome_c if outcome_c is not None else existing["outcome"], "mr": jdumps(refs),
                     "fl": jdumps(fl[:100]), "ag": agent or existing["agent"], "t": t,
                     "ct": t if completed else existing["completed_at"], "ref": ref},
                )
            row = scope.query_one("SELECT * FROM tasks WHERE project_id = :project_id AND ref = :ref", {"ref": ref})
            assert row is not None
            memory_ref = None
            if (self.cfg.auto_task_memory and row["status"] == "completed" and (row["summary"] or row["outcome"])
                    and not (existing is not None and existing["status"] == "completed")):
                body = "\n".join(x for x in (row["summary"], f"Outcome: {row['outcome']}" if row["outcome"] else None) if x)
                res = self.create(
                    scope, title=f"Task completed: {row['title']}"[:_MAX_TITLE], content=body, level=2, kind="task",
                    epistemic_status="inferred", source_type="task", source_id=ref, author=row["agent"], tags=["task"],
                    on_conflict="ignore",
                )
                memory_ref = res["memory"]["memory_id"]
                refs = jloads(row["memory_refs_json"], [])
                if memory_ref not in refs:
                    refs.append(memory_ref)
                    scope.execute(
                        "UPDATE tasks SET memory_refs_json = :mr WHERE project_id = :project_id AND ref = :ref",
                        {"mr": jdumps(refs), "ref": ref},
                    )
                    row = scope.query_one("SELECT * FROM tasks WHERE project_id = :project_id AND ref = :ref", {"ref": ref})
                    assert row is not None
        view = self._task_view(row)
        if memory_ref:
            view["history_memory_id"] = memory_ref
        if warnings:
            view["warnings"] = warnings
        return view

    def task_history(
        self, scope: ProjectScope, *, limit: int = 20, status: str | None = None, query: str | None = None, since: float | None = None,
    ) -> dict[str, Any]:
        where = ["project_id = :project_id"]
        params: dict[str, Any] = {}
        if status:
            if status not in _TASK_STATUSES:
                raise InvalidInput(f"status must be one of {', '.join(_TASK_STATUSES)}")
            where.append("status = :st")
            params["st"] = status
        if since:
            where.append("updated_at >= :since")
            params["since"] = since
        if query:
            where.append("(title LIKE :q ESCAPE '\\' OR summary LIKE :q ESCAPE '\\' OR outcome LIKE :q ESCAPE '\\')")
            params["q"] = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        clause = " AND ".join(where)
        total = int(scope.scalar(f"SELECT COUNT(*) FROM tasks WHERE {clause}", params, default=0))
        rows = scope.query(f"SELECT * FROM tasks WHERE {clause} ORDER BY updated_at DESC, id DESC LIMIT :lim",
                           {**params, "lim": max(1, min(limit, 200))})
        return {"total": total, "count": len(rows), "tasks": [self._task_view(r) for r in rows]}

    def recent_tasks(self, scope: ProjectScope, limit: int = 5) -> list[dict[str, Any]]:
        return self.task_history(scope, limit=limit)["tasks"]

    # ------------------------------------------------------------------ decisions
    def record_decision(
        self, scope: ProjectScope, *, title: str, decision: str, rationale: str | None = None,
        alternatives: list[str] | None = None, consequences: str | None = None, status: str = "accepted",
        supersedes: str | None = None, tags: list[str] | None = None, decided_by: str | None = None,
        epistemic_status: str | None = None, on_conflict: str = "flag", metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        decision = (decision or "").strip()
        if not decision:
            raise InvalidInput("decision text must not be empty")
        if status not in ("proposed", "accepted", "rejected"):
            raise InvalidInput("status must be 'proposed', 'accepted' or 'rejected'")
        lines = [f"Decision: {decision}", f"Status: {status}"]
        if rationale and rationale.strip():
            lines.append(f"Rationale: {rationale.strip()}")
        alts = [a.strip() for a in (alternatives or []) if a and a.strip()]
        if alts:
            lines.append("Alternatives considered: " + "; ".join(alts))
        if consequences and consequences.strip():
            lines.append(f"Consequences: {consequences.strip()}")
        if decided_by:
            lines.append(f"Decided by: {decided_by}")
        epi = epistemic_status or ("user_provided" if (decided_by or "").lower() == "user" else "inferred")
        meta = {**(metadata or {}), "decision_status": status}
        if status == "rejected":  # a rejected option is history/lesson, not a constraint on future work
            return self.create(
                scope, title=f"Rejected: {title}"[:_MAX_TITLE], content="\n".join(lines), level=2, kind="lesson",
                tags=["decision", "rejected", *(tags or [])], metadata=meta, epistemic_status=epi, importance=0.4,
                author=decided_by, on_conflict="ignore", source_type="decision",
            )
        return self.create(
            scope, title=title, content="\n".join(lines), level=1, kind="decision", tags=["decision", *(tags or [])],
            metadata=meta, epistemic_status=epi, importance=0.85 if status == "accepted" else 0.5, protected=True,
            author=decided_by, supersedes=supersedes, on_conflict=on_conflict, source_type="decision",
        )
