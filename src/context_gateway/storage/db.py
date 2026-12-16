"""SQLite access: one connection per Database, guarded by a re-entrant lock, WAL, nested transactions."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..errors import StorageError
from ..log import get_logger

log = get_logger("storage")

Params = Sequence[Any] | Mapping[str, Any]


class Database:
    def __init__(self, path: str | Path, busy_timeout_ms: int = 5000, *, read_only: bool = False):
        self.path = Path(path)
        self._read_only = read_only
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._depth = 0
        try:
            self._conn = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro" if read_only else str(self.path),
                uri=read_only, isolation_level=None, check_same_thread=False, timeout=busy_timeout_ms / 1000
            )
        except sqlite3.Error as exc:
            raise StorageError(f"cannot open database {self.path}: {exc}") from exc
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        if not read_only:
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._closed = False

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[Database]:
        """Atomic unit of work. Nested use becomes a SAVEPOINT so inner failures roll back only the inner scope."""
        with self._lock:
            depth = self._depth
            if depth == 0:
                self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            else:
                self._conn.execute(f"SAVEPOINT sp{depth}")
            self._depth += 1
            try:
                yield self
            except BaseException:
                self._depth -= 1
                if depth == 0:
                    self._conn.execute("ROLLBACK")
                else:
                    self._conn.execute(f"ROLLBACK TO sp{depth}")
                    self._conn.execute(f"RELEASE sp{depth}")
                raise
            else:
                self._depth -= 1
                if depth == 0:
                    self._conn.execute("COMMIT")
                else:
                    self._conn.execute(f"RELEASE sp{depth}")

    def execute(self, sql: str, params: Params = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def executemany(self, sql: str, seq: Sequence[Params]) -> None:
        with self._lock:
            self._conn.executemany(sql, seq)

    def query(self, sql: str, params: Params = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: Params = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def scalar(self, sql: str, params: Params = (), default: Any = None) -> Any:
        row = self.query_one(sql, params)
        return default if row is None or row[0] is None else row[0]

    def integrity_check(self) -> list[str]:
        rows = self.query("PRAGMA integrity_check")
        problems = [r[0] for r in rows if r[0] != "ok"]
        return problems

    def load_sqlite_vec(self) -> None:
        """Enable only the packaged extension, on this connection, before serving requests."""
        import sqlite_vec

        with self._lock:
            if not hasattr(self._conn, "enable_load_extension"):
                raise sqlite3.NotSupportedError("Python SQLite was built without loadable extensions")
            self._conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self._conn)
            finally:
                self._conn.enable_load_extension(False)

    def backup_to(self, dest: str | Path) -> Path:
        """Consistent online backup (SQLite backup API); safe while other connections write."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        target = sqlite3.connect(str(tmp))
        try:
            with self._lock:
                self._conn.backup(target)
            target.commit()
            target.execute("PRAGMA journal_mode=DELETE")  # the copy inherits WAL mode; keep a backup a single self-contained file
        finally:
            target.close()
        os.replace(tmp, dest)
        return dest

    def checkpoint(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                try:
                    if not self._read_only:
                        self._conn.execute("PRAGMA optimize")
                except sqlite3.Error:
                    pass
                self._conn.close()
                self._closed = True
