"""Dependency container: builds the engines once and hands out project-scoped handles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Settings
from .indexing.indexer import IndexReport, Indexer
from .log import get_logger
from .projects import ProjectRegistry
from .security.paths import PathGuard
from .security.secrets import SecretScanner
from .storage.db import Database
from .storage.migrations import migrate
from .storage.scope import ProjectScope
from .tokens.counter import TokenCounter

log = get_logger("services")


class Services:
    def __init__(self, settings: Settings, base_dir: Path | None = None):
        self.settings = settings
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.data_dir = settings.data_dir(self.base_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.db_path(self.base_dir), busy_timeout_ms=settings.storage.busy_timeout_ms)
        backup_dir = self.data_dir / "backups" if settings.storage.backup_before_migration else None
        self.applied_migrations = migrate(self.db, backup_dir=backup_dir)
        self.tokens = TokenCounter(settings.tokens.encoding, settings.tokens.tiktoken_mode, settings.tokens.chars_per_token)
        self.secrets = SecretScanner(settings.security.extra_secret_patterns)
        self.guard = PathGuard(settings.security.allowed_roots)
        self.projects = ProjectRegistry(self.db, self.guard)
        self.indexer = Indexer(settings, self.db, self.tokens, self.secrets, self.guard)

    def scope(self, project_id: str) -> ProjectScope:
        return self.projects.scope(project_id)

    def index(
        self, project_id: str, *, force: bool = False, paths: list[str] | None = None
    ) -> IndexReport:
        scope = self.scope(project_id)
        return self.indexer.index_project(scope, self.projects.root_of(project_id), force=force, paths=paths)

    def index_status(self, project_id: str) -> dict[str, Any]:
        return self.indexer.status(self.scope(project_id))

    def close(self) -> None:
        self.db.close()
