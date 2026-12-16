"""The single enforcement point for project isolation.

Project-data engines receive a ProjectScope, not a raw Database (the project registry, migrations and doctor use the
Database directly). All SQL executed through a scope must reference the `:project_id` named parameter and the value is
always injected from the scope itself, so a caller cannot choose another project's id. This is a syntactic check, not
a proof that the statement filters correctly (`:project_id IS NOT NULL` would pass); isolation of the public routes is
evidenced by the two-project tests (scenario 14).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from ..errors import ScopeViolation
from .db import Database

_PLACEHOLDER = re.compile(r":project_id\b")


class ProjectScope:
    __slots__ = ("_db", "project_id")

    def __init__(self, db: Database, project_id: str):
        self._db = db
        self.project_id = project_id

    def _bind(self, sql: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
        if not _PLACEHOLDER.search(sql):
            raise ScopeViolation(
                "scoped SQL must reference :project_id",
                hint="every statement executed through ProjectScope has to filter/insert on :project_id",
            )
        bound = dict(params or {})
        if "project_id" in bound:
            raise ScopeViolation("project_id cannot be supplied by callers; it is injected by the scope")
        bound["project_id"] = self.project_id
        return bound

    def execute(self, sql: str, params: Mapping[str, Any] | None = None) -> sqlite3.Cursor:
        return self._db.execute(sql, self._bind(sql, params))

    def query(self, sql: str, params: Mapping[str, Any] | None = None) -> list[sqlite3.Row]:
        return self._db.query(sql, self._bind(sql, params))

    def query_one(self, sql: str, params: Mapping[str, Any] | None = None) -> sqlite3.Row | None:
        return self._db.query_one(sql, self._bind(sql, params))

    def scalar(self, sql: str, params: Mapping[str, Any] | None = None, default: Any = None) -> Any:
        return self._db.scalar(sql, self._bind(sql, params), default)

    def executemany(self, sql: str, rows: list[Mapping[str, Any]]) -> None:
        if not rows:
            return
        self._bind(sql, None)  # validates the :project_id placeholder
        for r in rows:
            if "project_id" in r:
                raise ScopeViolation("project_id cannot be supplied by callers; it is injected by the scope")
        self._db.executemany(sql, [{**r, "project_id": self.project_id} for r in rows])

    def insert(self, table: str, values: Mapping[str, Any]) -> int:
        if not re.fullmatch(r"[a-z_]+", table):
            raise ScopeViolation(f"invalid table name {table!r}")
        if "project_id" in values:
            raise ScopeViolation("project_id cannot be supplied by callers; it is injected by the scope")
        cols = ["project_id", *values.keys()]
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES (:project_id, {', '.join(':' + k for k in values)})"
        cur = self.execute(sql, values)
        return int(cur.lastrowid or 0)

    @contextmanager
    def transaction(self) -> Iterator[ProjectScope]:
        with self._db.transaction():
            yield self

    def bump_data_version(self) -> None:
        self.execute("UPDATE projects SET data_version = data_version + 1 WHERE id = :project_id")

    def data_version(self) -> int:
        return int(self.scalar("SELECT data_version FROM projects WHERE id = :project_id", default=0))

    @contextmanager
    def ranked_fts(self, corpus: Literal["chunks", "memories"]) -> Iterator[str]:
        """FTS5 computes BM25 over the whole virtual table, before SQL project filters.

        Reuse a connection-local index for each searched project in a shared DB. Read the
        version, sync and rank in one snapshot, without reserving the main DB for writing.
        Keep the version in temp too, so a surrounding transaction rollback undoes both.
        """
        if corpus not in ("chunks", "memories"):
            raise ScopeViolation("unknown search corpus")
        with self._db.transaction(immediate=False):
            if not self.scalar("SELECT EXISTS(SELECT 1 FROM projects WHERE id != :project_id)"):
                yield f"{corpus}_fts"
                return
            name = f"rank_{corpus}_{hashlib.sha256(self.project_id.encode()).hexdigest()}"
            self._db.execute("CREATE TEMP TABLE IF NOT EXISTS rank_versions (name TEXT PRIMARY KEY, version INTEGER)")
            version = self.data_version()
            prior = self._db.scalar("SELECT version FROM temp.rank_versions WHERE name = ?", (name,))
            if prior != version:
                if corpus == "chunks":
                    columns, tokenizer = "content, terms, path", "porter unicode61 remove_diacritics 2"
                else:
                    columns, tokenizer = "title, content, tags, terms", "unicode61 remove_diacritics 2"
                if prior is None:
                    self._db.execute(f"CREATE VIRTUAL TABLE temp.{name} USING fts5({columns}, tokenize='{tokenizer}')")
                elif corpus == "chunks":
                    # Chunk IDs are immutable and AUTOINCREMENT; an edit gets new IDs.
                    self.execute(f"DELETE FROM temp.{name} WHERE rowid NOT IN "
                                 "(SELECT id FROM chunks WHERE project_id = :project_id)")
                else:
                    # Memories can change in place, including tags and titles.
                    self._db.execute(f"DELETE FROM temp.{name}")
                missing = f" AND id NOT IN (SELECT rowid FROM temp.{name})" if prior is not None and corpus == "chunks" else ""
                self.execute(
                    f"INSERT INTO temp.{name}(rowid, {columns}) SELECT rowid, {columns} FROM {corpus}_fts "
                    f"WHERE rowid IN (SELECT id FROM {corpus} WHERE project_id = :project_id{missing})"
                )
                self._db.execute("INSERT OR REPLACE INTO temp.rank_versions VALUES (?, ?)", (name, version))
            yield name
