"""Project-scoped maintenance of rebuildable data. Never delete project identities or history."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

from ..errors import ProjectNotFound
from .db import Database
from .scope import ProjectScope


def clear_file_index(scope: ProjectScope) -> dict[str, int]:
    """Called inside the prune or restore transaction, before bumping the project version or committing."""
    removed = {
        "chunks_fts": scope.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE project_id = :project_id)"
        ).rowcount,
        "chunk_vectors": scope.execute(
            "DELETE FROM vectors WHERE project_id = :project_id AND owner_type = 'chunk'"
        ).rowcount,
    }
    for table in ("symbols", "deps", "chunks", "sources"):
        removed[table] = scope.execute(f"DELETE FROM {table} WHERE project_id = :project_id").rowcount
    return removed


def prune_cache(scope: ProjectScope, *, before: float | None = None, preview: bool = False,
                clearing_files: bool = False) -> int:
    """Retain all hashes still owned by chunks or memories, even without a current vector."""
    where = ("project_id = :project_id AND content_hash NOT IN "
             "(SELECT content_hash FROM memories WHERE project_id = :project_id)")
    if not (preview and clearing_files):
        where += (" AND NOT EXISTS (SELECT 1 FROM chunks WHERE project_id = :project_id "
                  "AND chunks.content_hash = embedding_cache.content_hash)")
    if before is not None:
        where += " AND last_used < :before"
    if preview:
        return int(scope.scalar(f"SELECT COUNT(*) FROM embedding_cache WHERE {where}", {"before": before}))
    return scope.execute(f"DELETE FROM embedding_cache WHERE {where}", {"before": before}).rowcount


def _root_status(root: Path) -> str:
    # A broken link, missing parent, disconnected share or inaccessible device is not a deleted checkout.
    if not root.is_absolute() or root == root.parent:
        return "unavailable"
    try:
        try:
            return "present" if stat.S_ISDIR(root.lstat().st_mode) else "unavailable"
        except FileNotFoundError as exc:
            if getattr(exc, "winerror", None) not in (None, 2, 3):
                return "unavailable"
            if root.parent.resolve(strict=True) == root.parent and stat.S_ISDIR(root.parent.stat().st_mode):
                return "missing"
    except (OSError, RuntimeError):
        return "unavailable"
    return "unavailable"


def prune_projects(db: Database, *, project_id: str | None = None, cache_only: bool = False,
                   apply_plan: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Preview, or recheck a preview after backup. Never expand the set of deletion targets."""
    apply = apply_plan is not None
    targets = {r["project_id"]: r for r in apply_plan or []}
    projects = db.query("SELECT id FROM projects WHERE (? IS NULL OR id = ?) ORDER BY id", (project_id, project_id))
    if project_id is not None and not projects:
        raise ProjectNotFound(f"unknown project {project_id!r}")
    results = []
    for project in projects:
        scope = ProjectScope(db, project["id"])
        target = targets.get(scope.project_id)
        if apply and target is None:
            continue
        # The indexer commits its running marker before writing any files. BEGIN IMMEDIATE
        # excludes new markers until this project's entire cleanup has committed.
        with db.transaction(immediate=apply):
            root = Path(scope.scalar("SELECT root_path FROM projects WHERE id = :project_id"))
            status = "cache-only" if cache_only else _root_status(root)
            version = scope.data_version()
            if target and (str(root) != target["root_path"] or status != target["status"]
                           or version != target["data_version"]):
                status = "changed"
            if scope.scalar("SELECT EXISTS(SELECT 1 FROM index_runs WHERE project_id = :project_id AND status = 'running')"):
                status = "busy"
            row: dict[str, Any] = {"project_id": scope.project_id, "root_path": str(root), "status": status,
                                  "data_version": version, "sources": 0, "chunks": 0, "cache_entries": 0}
            results.append(row)
            if status in ("unavailable", "busy", "changed"):
                continue
            if status == "missing":
                if apply:
                    removed = clear_file_index(scope)
                    if any(removed.values()):
                        scope.bump_data_version()
                    row.update(sources=removed["sources"], chunks=removed["chunks"])
                else:
                    for table in ("sources", "chunks"):
                        row[table] = scope.scalar(f"SELECT COUNT(*) FROM {table} WHERE project_id = :project_id")
            row["cache_entries"] = prune_cache(scope, preview=not apply, clearing_files=status == "missing")
    return results
