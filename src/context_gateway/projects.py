"""Project registry: registration, state, sharing grants. Projects are the isolation unit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .errors import InvalidInput, ProjectExists, ProjectNotFound, VersionConflict
from .security.paths import PathGuard
from .storage.db import Database
from .storage.scope import ProjectScope
from .util import PROJECT_ID_RE, jdumps, jloads, now, iso, slugify

_MAX_STATE_BYTES = 256_000


class ProjectRegistry:
    def __init__(self, db: Database, guard: PathGuard):
        self.db = db
        self.guard = guard

    # ------------------------------------------------------------------ helpers
    def _row(self, project_id: str):
        row = self.db.query_one("SELECT * FROM projects WHERE id = ? AND archived = 0", (project_id,))
        if row is None:
            raise ProjectNotFound(
                f"project {project_id!r} is not registered",
                hint="register it with context_assemble(root_path=...) or project_register (or `context-gateway init`)",
            )
        return row

    def exists(self, project_id: str) -> bool:
        return self.db.query_one("SELECT 1 FROM projects WHERE id = ? AND archived = 0", (project_id,)) is not None

    def scope(self, project_id: str) -> ProjectScope:
        self._row(project_id)
        return ProjectScope(self.db, project_id)

    def root_of(self, project_id: str) -> Path:
        return Path(self._row(project_id)["root_path"])

    @staticmethod
    def _public(row) -> dict[str, Any]:
        return {
            "project_id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "root_path": row["root_path"],
            "created_at": iso(row["created_at"]),
            "updated_at": iso(row["updated_at"]),
        }

    # ------------------------------------------------------------------ lifecycle
    def register(
        self,
        root_path: str,
        *,
        project_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        root = self.guard.validate_root(root_path)
        pid = project_id or slugify(name or root.name)
        if not PROJECT_ID_RE.fullmatch(pid):
            raise InvalidInput(
                f"invalid project_id {pid!r}", hint="use 1-64 chars: lowercase letters, digits, '-', '_', '.'"
            )
        existing = self.db.query_one("SELECT * FROM projects WHERE id = ?", (pid,))
        if existing is not None:
            if Path(existing["root_path"]) == root and not existing["archived"]:
                return self._public(existing), False
            raise ProjectExists(
                f"project id {pid!r} is already registered for a different root ({existing['root_path']})",
                hint="choose a different project_id",
            )
        t = now()
        self.db.execute(
            "INSERT INTO projects (id, name, description, root_path, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (pid, name or root.name, description, str(root), t, t),
        )
        return self._public(self._row(pid)), True

    def get(self, project_id: str) -> dict[str, Any]:
        return self._public(self._row(project_id))

    def ids_for_root(self, root_path: str) -> list[str]:
        """Ids of the registered projects whose root is `root_path` (validated the way `register` validates it, and
        compared case-insensitively on Windows), so a root registered under a custom id is found, not duplicated.
        A root that only archived projects hold is refused rather than silently started under a new, empty id."""
        want = os.path.normcase(str(self.guard.validate_root(root_path)))
        rows = [r for r in self.db.query("SELECT id, root_path, archived FROM projects ORDER BY id")
                if os.path.normcase(r["root_path"]) == want]
        active = [r["id"] for r in rows if not r["archived"]]
        if rows and not active:
            raise ProjectExists(f"this root belongs to archived project {rows[0]['id']!r}",
                                hint="pass project_id to register it under a new id")
        return active

    def list(self) -> list[dict[str, Any]]:
        return [self._public(r) for r in self.db.query("SELECT * FROM projects WHERE archived = 0 ORDER BY id")]

    def archive(self, project_id: str) -> None:
        self._row(project_id)
        self.db.execute("UPDATE projects SET archived = 1, updated_at = ? WHERE id = ?", (now(), project_id))

    # ------------------------------------------------------------------ state
    def get_state(self, project_id: str) -> dict[str, Any]:
        row = self._row(project_id)
        return {"state": jloads(row["state_json"], {}), "state_version": int(row["state_version"]),
                "updated_at": iso(row["updated_at"])}

    def update_state(
        self, project_id: str, patch: dict[str, Any], *, expected_version: int | None = None, replace: bool = False
    ) -> dict[str, Any]:
        """Shallow-merge `patch` into the project state (keys set to null are removed). Optimistic concurrency."""
        if len(jdumps(patch)) > _MAX_STATE_BYTES:
            raise InvalidInput("state patch is too large", hint=f"limit is {_MAX_STATE_BYTES} bytes")
        with self.db.transaction():
            row = self._row(project_id)
            if expected_version is not None and int(row["state_version"]) != expected_version:
                raise VersionConflict(
                    f"state_version is {row['state_version']}, expected {expected_version}",
                    hint="re-read with project_get_state and retry",
                    details={"current_version": int(row["state_version"])},
                )
            state = {} if replace else jloads(row["state_json"], {})
            for k, v in patch.items():
                if v is None:
                    state.pop(k, None)
                else:
                    state[k] = v
            blob = jdumps(state)
            if len(blob) > _MAX_STATE_BYTES:
                raise InvalidInput("resulting project state is too large", hint=f"limit is {_MAX_STATE_BYTES} bytes")
            self.db.execute(
                "UPDATE projects SET state_json = ?, state_version = state_version + 1, updated_at = ? WHERE id = ?",
                (blob, now(), project_id),
            )
        return self.get_state(project_id)

    # ------------------------------------------------------------------ cross-project sharing (CLI only)
    def grant(self, grantor: str, grantee: str, scope: str = "read") -> None:
        self._row(grantor)
        self._row(grantee)
        if grantor == grantee:
            raise InvalidInput("a project cannot grant itself access")
        self.db.execute(
            "INSERT OR REPLACE INTO project_grants (grantor, grantee, scope, created_at) VALUES (?,?,?,?)",
            (grantor, grantee, scope, now()),
        )

    def revoke(self, grantor: str, grantee: str) -> bool:
        cur = self.db.execute("DELETE FROM project_grants WHERE grantor = ? AND grantee = ?", (grantor, grantee))
        return cur.rowcount > 0

    def readable_projects(self, project_id: str) -> list[str]:
        """Other projects that granted `project_id` read access (explicit authorization only)."""
        return [
            r["grantor"]
            for r in self.db.query(
                "SELECT g.grantor FROM project_grants g JOIN projects p ON p.id = g.grantor AND p.archived = 0 "
                "WHERE g.grantee = ?",
                (project_id,),
            )
        ]

    def grants(self) -> list[dict[str, Any]]:
        return [
            {"grantor": r["grantor"], "grantee": r["grantee"], "scope": r["scope"], "created_at": iso(r["created_at"])}
            for r in self.db.query("SELECT * FROM project_grants ORDER BY grantor, grantee")
        ]
