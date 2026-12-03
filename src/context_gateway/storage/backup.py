"""Backup and restore of the workspace database (a single SQLite file holds every project)."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from ..errors import InvalidInput, PathViolation, StorageError
from ..security.paths import PathGuard
from ..util import PROJECT_ID_RE
from .db import Database
from .migrations import latest_version, migrate


def backup_name() -> str:
    return time.strftime("gateway-%Y%m%d-%H%M%S.db")


def verify_database_file(path: Path) -> dict[str, Any]:
    """Open `path` read-only and check it is an intact gateway database this version can use."""
    if not path.is_file():
        raise InvalidInput(f"backup file not found: {path}")
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise InvalidInput(f"cannot open {path} as a database: {exc}") from exc
    try:
        try:
            version = int(conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] or 0) if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='schema_migrations'").fetchone() else 0
            problems = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall() if r[0] != "ok"]
        except sqlite3.Error as exc:
            raise InvalidInput(f"{path} is not a Context Gateway database: {exc}") from exc
        projects = 0
        if 0 < version <= latest_version():
            try:
                projects = int(conn.execute("SELECT count(*) FROM projects").fetchone()[0])
            except sqlite3.Error as exc:
                raise InvalidInput(f"{path} is not a Context Gateway database: {exc}") from exc
    finally:
        conn.close()
    if problems:
        raise InvalidInput(f"{path} failed integrity_check: {'; '.join(problems[:3])}")
    if version == 0:
        raise InvalidInput(f"{path} is not a Context Gateway database (no schema_migrations)")
    if version > latest_version():
        raise InvalidInput(
            f"{path} has schema v{version}, newer than this gateway supports (v{latest_version()})",
            hint="upgrade context-gateway before restoring this backup",
        )
    return {"path": str(path), "schema_version": version, "projects": projects, "bytes": path.stat().st_size}


def create_backup(db: Database, dest: Path | None, backup_dir: Path) -> dict[str, Any]:
    """Consistent online backup (safe while the server runs), verified after writing. `dest` may be a file or a directory."""
    if dest is None:
        target = backup_dir / backup_name()
    elif dest.is_dir() or str(dest).endswith(("\\", "/")):
        target = dest / backup_name()
    else:
        target = dest
    if target.resolve() == db.path.resolve():
        raise InvalidInput("the backup destination is the live database")
    db.backup_to(target)
    try:
        return verify_database_file(target)
    except InvalidInput as exc:
        target.unlink(missing_ok=True)
        raise StorageError(f"backup verification failed, copy removed: {exc}") from exc


def parse_remap_specs(specs: list[str] | None) -> dict[str, str]:
    """Parse repeated `PROJECT_ID=PATH` arguments; each project may be remapped once."""
    out: dict[str, str] = {}
    for spec in specs or []:
        pid, sep, path = spec.partition("=")
        pid, path = pid.strip(), path.strip()
        if not sep or not pid or not path:
            raise InvalidInput(f"invalid --remap {spec!r}", hint="use --remap PROJECT_ID=NEW_ROOT")
        if not PROJECT_ID_RE.fullmatch(pid):
            raise InvalidInput(f"invalid project id in --remap {spec!r}")
        if pid in out:
            raise InvalidInput(f"project {pid!r} is remapped more than once")
        out[pid] = path
    return out


# Everything derived from a project's files. Memories, tasks, project state, receipts and analytics are history
# and stay; chunk vectors and the embedding cache are recomputed by the next index run.
_FILE_DERIVED: tuple[tuple[str, str], ...] = (
    ("chunks_fts", "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE project_id = :pid)"),
    ("chunk_vectors", "DELETE FROM vectors WHERE project_id = :pid AND owner_type = 'chunk'"),
    ("embedding_cache", "DELETE FROM embedding_cache WHERE project_id = :pid"),
    ("symbols", "DELETE FROM symbols WHERE project_id = :pid"),
    ("deps", "DELETE FROM deps WHERE project_id = :pid"),
    ("chunks", "DELETE FROM chunks WHERE project_id = :pid"),
    ("sources", "DELETE FROM sources WHERE project_id = :pid"),
)


def _validate_destinations(remap: dict[str, str], guard: PathGuard, data_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    data = data_dir.resolve()
    for pid, raw in remap.items():
        root = guard.validate_root(raw)
        if root == data or root.is_relative_to(data):
            raise PathViolation(f"--remap {pid}: {root} is inside the gateway data directory")
        resolved[pid] = root
    return resolved


def _live_data_versions(db_path: Path) -> dict[str, int]:
    if not db_path.exists():
        return {}
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            return {r[0]: int(r[1]) for r in conn.execute("SELECT id, data_version FROM projects")}
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


def _prepare(work: Database, roots: dict[str, Path], live_versions: dict[str, int]) -> dict[str, Any]:
    """Migrate the staged copy and apply remaps in one transaction; the live database is not touched."""
    migrated = migrate(work)
    rows = {r["id"]: r for r in work.query("SELECT id, root_path, data_version FROM projects")}
    unknown = sorted(set(roots) - set(rows))
    if unknown:
        raise InvalidInput(f"--remap names project(s) not in the backup: {', '.join(unknown)}",
                           hint=f"projects in the backup: {', '.join(sorted(rows)) or '(none)'}")
    remapped: list[dict[str, Any]] = []
    t = time.time()
    with work.transaction():
        # Strictly above both the backup's and the live database's counter, so no process cache keyed on an
        # earlier version can match restored content.
        for pid, row in rows.items():
            dv = max(int(row["data_version"]), live_versions.get(pid, 0)) + 1
            work.execute("UPDATE projects SET data_version = ? WHERE id = ?", (dv, pid))
        for pid, root in sorted(roots.items()):
            removed = {}
            for name, sql in _FILE_DERIVED:
                removed[name] = work.execute(sql, {"pid": pid}).rowcount
            work.execute(
                "UPDATE index_runs SET status = 'interrupted', error = 'restored to a different root', finished_at = ? "
                "WHERE project_id = ? AND status = 'running'", (t, pid))
            work.execute("UPDATE projects SET root_path = ?, updated_at = ? WHERE id = ?", (str(root), t, pid))
            remapped.append({"project_id": pid, "old_root": rows[pid]["root_path"], "new_root": str(root),
                             "removed": removed, "reindex_required": True,
                             "hint": f"context-gateway index --project {pid}"})
    problems = work.integrity_check()
    if problems:
        raise StorageError(f"restored database failed integrity_check: {'; '.join(problems[:3])}",
                           hint="the live database was not changed")
    stale = sorted(
        ({"project_id": pid, "root_path": row["root_path"]} for pid, row in rows.items()
         if pid not in roots and not Path(row["root_path"]).is_dir()),
        key=lambda r: r["project_id"],
    )
    return {"migrations_applied": migrated, "projects": len(rows), "remapped": remapped, "stale_roots": stale}


def restore_backup(
    db_path: Path, src: Path, safety_dir: Path, *, remap: dict[str, str] | None = None, guard: PathGuard | None = None,
) -> dict[str, Any]:
    """Replace the live database with `src`.

    The backup is verified, staged in a temporary copy next to the live database, migrated and (optionally)
    remapped there. Only then is the current database saved to `safety_dir` and replaced in one SQLite backup-API
    transaction, which refuses to overwrite a database another process is writing to. Any failure before that
    leaves the live database unchanged.

    `remap` moves projects to new, validated roots (`{project_id: path}`); their file-derived index (sources,
    chunks, FTS, symbols, deps, chunk vectors, embedding cache) is dropped so no content from the old root is
    served, while memories, tasks, state, receipts and analytics are kept. Nothing is relocated implicitly:
    projects whose roots are missing here are reported in `stale_roots`."""
    info = verify_database_file(src)
    if src.resolve() == db_path.resolve():
        raise InvalidInput("the backup file is the live database")
    roots = _validate_destinations(remap or {}, guard or PathGuard(), db_path.parent) if remap else {}
    live_versions = _live_data_versions(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    stage = db_path.with_name(f".{db_path.name}.restore-{os.getpid()}-{time.time_ns()}")
    try:
        source = sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)
        target = sqlite3.connect(str(stage))
        try:
            source.backup(target)
            target.commit()
        finally:
            source.close()
            target.close()
        work = Database(stage)
        try:
            result = _prepare(work, roots, live_versions)
            work.checkpoint()
            work.execute("PRAGMA journal_mode=DELETE")
        finally:
            work.close()
        safety: Path | None = None
        if db_path.exists():
            live = Database(db_path)
            try:
                safety = live.backup_to(safety_dir / f"pre-restore-{backup_name()}")
            finally:
                live.close()
        source = sqlite3.connect(str(stage))
        target = sqlite3.connect(str(db_path), timeout=2.0)
        try:
            try:
                source.backup(target)
                target.commit()
            except sqlite3.Error as exc:
                raise StorageError(
                    f"could not overwrite the live database: {exc}",
                    hint="stop the MCP server and any other context-gateway process, then retry; the live database was not changed"
                    if "lock" in str(exc).lower() or "busy" in str(exc).lower() else None,
                ) from exc
        finally:
            source.close()
            target.close()
    finally:
        for p in (stage, stage.with_name(stage.name + "-wal"), stage.with_name(stage.name + "-shm"),
                  stage.with_name(stage.name + "-journal")):
            p.unlink(missing_ok=True)
    return {**info, "restored_to": str(db_path), "safety_copy": str(safety) if safety else None, **result}
