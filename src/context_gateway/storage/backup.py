"""Backup and restore of the workspace database (a single SQLite file holds every project)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from ..errors import InvalidInput, StorageError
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


def restore_backup(db_path: Path, src: Path, safety_dir: Path) -> dict[str, Any]:
    """Replace the live database with `src`.

    The backup is verified first, the current database is copied to `safety_dir` (so a restore is itself
    undoable), and the contents are copied through SQLite's backup API, which refuses to overwrite a database
    another process is writing to. Older schema versions are migrated afterwards."""
    info = verify_database_file(src)
    if src.resolve() == db_path.resolve():
        raise InvalidInput("the backup file is the live database")
    safety: Path | None = None
    if db_path.exists():
        live = Database(db_path)
        try:
            safety = live.backup_to(safety_dir / f"pre-restore-{backup_name()}")
        finally:
            live.close()
    source = sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)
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
    db = Database(db_path)
    try:
        migrated = migrate(db)
        problems = db.integrity_check()
        projects = int(db.scalar("SELECT count(*) FROM projects", default=0))
    finally:
        db.close()
    if problems:
        raise StorageError(f"restored database failed integrity_check: {'; '.join(problems[:3])}",
                           hint=f"the previous database is saved at {safety}" if safety else None)
    return {**info, "restored_to": str(db_path), "safety_copy": str(safety) if safety else None,
            "migrations_applied": migrated, "projects": projects}
